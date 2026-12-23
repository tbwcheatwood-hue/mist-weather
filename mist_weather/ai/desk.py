"""Weather Desk: calculations in code, explanation in the model, citations always.

Routing:
  * alert / warning questions bypass the model completely;
  * dry-window, gap and general answers are first computed deterministically;
  * an opt-in local model may rephrase the deterministic answer as strict JSON;
  * every number and citation in that JSON is validated against the validated
    draft, otherwise the deterministic answer is returned with a reason.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import replace
from datetime import datetime
from decimal import Decimal, InvalidOperation

from ..analysis.snapshot import build_snapshot, format_snapshot_text
from ..contracts import (
    AIEndpointConfig,
    AIStreamChunk,
    AppMode,
    DryWindowPreset,
    SupplementalMetrics,
    default_ai_base_url,
    normalize_ai_provider,
)
from ..util import format_local, iso_utc, to_local, to_utc, utcnow
from .base import (
    AdapterCancelled,
    AdapterError,
    AIAdapter,
    Citation,
    DeskAnswer,
    DeskRequest,
    _emit,
    make_adapter,
)
from .lmstudio import DEFAULT_LMSTUDIO_URL, LMStudioAdapter
from .ollama import DEFAULT_OLLAMA_URL, OllamaAdapter
from .tools import ToolError, WeatherTools

DEFAULT_ALERTS_URL = "https://www.weather.gov/"
NWS_ALERTS_API = "https://api.weather.gov/alerts/active"

_GAP_RE = re.compile(
    r"\bgap\b|\bmissing (frame|scan|data|hour|radar)\b|\bwhy (is|are) (there|this|it) (blank|empty|missing|no data)\b"
    r"|\bblank (spot|area|region|patch)\b|\bwhy .* (blank|empty)\b",
    re.I,
)
_ALERT_RE = re.compile(
    r"\b(warning|warnings|alert|alerts|watch|watches|advisory|advisories|tornado|severe thunderstorm|flash flood|evacuat\w*|shelter)\b",
    re.I,
)
_DRY_RE = re.compile(
    r"\bdriest\b|\bdry (window|period|stretch|two[- ]hour)\b|\bbest (time|window|two[- ]hour)\b.*\b(rain|dry|outdoor)\b"
    r"|\bleast rain\b|\blowest (rain|precipitation)\b|\bwhen .* (least|lowest) .*(rain|precip)",
    re.I,
)
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
_MORNING_RE = re.compile(r"\bmorning (brief|briefing)\b|\bdaily brief\b|\bstart of (the )?day\b", re.I)
_STORM_THREAT_RE = re.compile(
    r"\bstorm threat\b|\bstorm check\b|\b(threat|risk|chance) of (severe )?storms?\b|\bsevere weather (check|threat)\b",
    re.I,
)
_COMPARE_RE = re.compile(
    r"\bcompare\b.*\b(cities|city|locations|location|saved|places)\b|\b(saved|other) (cities|locations)\b.*\bcompare\b",
    re.I,
)
_WEEKLY_RE = re.compile(
    r"\bweekly (severe[- ]weather )?(summary|review|recap|report|outlook)\b"
    r"|\b(this|past|last) week'?s? (severe[- ]weather|weather)\b"
    r"|\bweek in review\b|\bsevere[- ]weather (week|weekly) (summary|review|recap)\b"
    r"|\bweekly severe weather\b",
    re.I,
)
_WARNING_CLAIM_RE = re.compile(
    r"\b(tornado|severe thunderstorm|flash flood) warning(s)?\b"
    r"|\b(tornado|flash flood) emergency\b|\bparticularly dangerous situation\b"
    r"|\bwarning (is |has been )?(now )?(issued|in effect|active)\b",
    re.I,
)
_RADAR_TERM_RE = re.compile(
    r"\b(?:dbz|vil|mesh|gate[- ]to[- ]gate shear|lightning jump|echo top|correlation coefficient|cc drop)\b",
    re.I,
)
_OPENAI_COMPATIBLE_PROVIDERS = {"lm_studio", "llama_server", "vllm", "openai_compatible"}
_PROVIDER_ALIASES = {
    "lmstudio": "lm_studio",
    "lm-studio": "lm_studio",
    "llama-server": "llama_server",
    "openai": "openai_compatible",
    "openai-compatible": "openai_compatible",
}


def classify_intent(question: str) -> str:
    """Classify a question into alerts, gap, dry_window, morning_brief, storm_threat, compare_locations, weekly_summary or general."""
    q = (question or "").strip()
    if _WEEKLY_RE.search(q):
        return "weekly_summary"
    if _ALERT_RE.search(q):
        return "alerts"
    if _GAP_RE.search(q):
        return "gap"
    if _DRY_RE.search(q):
        return "dry_window"
    if _MORNING_RE.search(q):
        return "morning_brief"
    if _COMPARE_RE.search(q):
        return "compare_locations"
    if _STORM_THREAT_RE.search(q):
        return "storm_threat"
    return "general"


def _clock(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


def _ms(start: float) -> int:
    return int(round((time.monotonic() - start) * 1000))


def _normalise_number(token: str) -> str:
    try:
        d = Decimal(token)
    except InvalidOperation:
        return token
    if d == d.to_integral():
        return str(int(d))
    text = format(d.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def extract_numbers(text: str) -> set[str]:
    """All numeric tokens in text, normalised so 5, 5.0 and 05 compare equal."""
    return {_normalise_number(m.group(0)) for m in _NUMBER_RE.finditer(text or "")}


def _forecast_source_url(snapshot) -> str:
    if snapshot is None:
        return ""
    if snapshot.forecast_status.url:
        return snapshot.forecast_status.url
    for p in snapshot.provenance:
        product = (p.product or "").lower()
        if "hourly" in product or "forecast" in product:
            if p.url:
                return p.url
    return ""


def _compact_prompt_snapshot(snapshot_data: dict, draft: DeskAnswer) -> dict:
    """Keep the model prompt small enough for local 4k-context models.

    The deterministic draft is authoritative; the snapshot only gives the model
    context. Full arrays/frames remain in the validated snapshot for tools.
    """
    data = dict(snapshot_data or {})
    hourly = list(data.get("active_forecast_periods") or data.get("hourly") or [])
    keys = set(getattr(draft, "highlight_period_keys", []) or [])
    selected: list = []
    for period in hourly:
        if isinstance(period, dict) and period.get("start") in keys:
            selected.append(period)
    for period in hourly:
        if len(selected) >= 8:
            break
        if period not in selected:
            selected.append(period)

    def clip(value, limit: int):
        if isinstance(value, str) and len(value) > limit:
            return value[:limit - 3] + "..."
        return value

    def compact_hour(period: dict) -> dict:
        out = {k: period.get(k) for k in (
            "start", "start_local", "temperature_f", "pop_percent", "wind_speed_mph",
            "wind_gust_mph", "short_forecast", "source_id",
        ) if k in period}
        if "short_forecast" in out:
            out["short_forecast"] = clip(out["short_forecast"], 160)
        return out

    compact_hours = [compact_hour(p) for p in selected[:8] if isinstance(p, dict)]
    if "active_forecast_periods" in data:
        data["active_forecast_periods"] = compact_hours
    if "hourly" in data:
        data["hourly"] = compact_hours

    def compact_day(period: dict) -> dict:
        out = {k: period.get(k) for k in (
            "name", "start_local", "temperature_f", "pop_percent", "wind_speed_mph", "short_forecast",
        ) if k in period}
        if "short_forecast" in out:
            out["short_forecast"] = clip(out["short_forecast"], 160)
        return out

    data["daily"] = [compact_day(p) for p in list(data.get("daily") or [])[:5] if isinstance(p, dict)]
    alerts = data.get("alerts")
    if isinstance(alerts, dict):
        def compact_alert(item: dict) -> dict:
            out = {k: item.get(k) for k in ("id", "event", "severity", "lifecycle", "headline", "expires")
                   if k in item}
            for key in ("headline", "event"):
                value = out.get(key)
                if isinstance(value, str) and len(value) > 120:
                    out[key] = value[:117] + "..."
            return out

        compact_alerts = dict(alerts)
        if "detail" in compact_alerts:
            compact_alerts["detail"] = clip(compact_alerts["detail"], 160)
        items = alerts.get("items")
        if isinstance(items, list):
            compact_alerts["items"] = [compact_alert(a) for a in items[:3] if isinstance(a, dict)]
        historical = alerts.get("historical_items")
        if isinstance(historical, list):
            compact_alerts["historical_items"] = [
                {k: a.get(k) for k in ("event", "lifecycle", "expires") if k in a}
                for a in historical[:2] if isinstance(a, dict)
            ]
        data["alerts"] = compact_alerts
    radar = data.get("radar")
    if isinstance(radar, dict):
        keep = ("mode", "layer", "units", "slice", "cursor_frame_id", "cursor_time", "cursor_missing")
        data["radar"] = {k: radar.get(k) for k in keep if k in radar}
    prov = data.get("provenance")
    if isinstance(prov, list):
        data["provenance"] = [
            {k: p.get(k) for k in ("source_id", "source", "product", "mode", "url") if k in p}
            for p in prov[:2] if isinstance(p, dict)
        ]
    ids = data.get("source_ids")
    if isinstance(ids, list):
        data["source_ids"] = ids[:4]
    return data


def _prepare_messages(question: str, snapshot_data: dict, draft: DeskAnswer) -> list[dict]:
    allowed = [{"id": c.id, "label": c.label, "action": c.action} for c in draft.citations]
    system = (
        "You are the MIST Weather Desk guide. You explain; the validated data answers. "
        "You are read-only. Never issue, upgrade, downgrade, suppress or retime a weather warning. "
        "Use only facts and numbers in the DETERMINISTIC ANSWER. Do not add any new number, time, place, "
        "measurement, forecast, or hazard claim. Do not calculate. Every number-bearing claim must stay "
        "tied to the validated draft. Reply with ONLY one JSON object and no markdown: "
        '{"headline":"...","explanation":"...","citation_ids":["..."]}. '
        "citation_ids must be a subset of ALLOWED CITATIONS. Keep the meaning and caveats of the draft, "
        "including any statement that a rain chance is not a guarantee. Keep the answer concise."
    )
    if draft.kind == "dry_window":
        system += (
            " The explanation must contain the hourly rain-chance percentages shown in the draft, "
            "tie each percentage to its hour (for example '5% at 2 PM'), "
            "and contain the exact phrase 'not a guarantee'."
        )
    user = (
        f"QUESTION: {question}\n\n"
        f"ALLOWED CITATIONS: {json.dumps(allowed, ensure_ascii=False)}\n\n"
        f"DETERMINISTIC ANSWER (validated): {json.dumps({'headline': draft.headline, 'text': draft.text}, ensure_ascii=False)}\n\n"
        f"STRUCTURED SNAPSHOT: {format_snapshot_text(_compact_prompt_snapshot(snapshot_data, draft))}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_model_json(raw: str) -> dict:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model did not return a JSON object.")
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("Model returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise ValueError("Model JSON must be an object.")
    return data


def _find_wrong_place(text: str, known_places: list[str], current_label: str, draft_text: str) -> str | None:
    """Return a different known place named by the model, unless the draft already names it.

    Radar-only gap answers have no weather location loaded (``current_label`` is
    empty), so naming the storm's town there is not a place confusion.
    """
    if not (current_label or "").strip():
        return None
    model_l = (text or "").lower()
    draft_l = (draft_text or "").lower()
    current_l = (current_label or "").lower()
    current_city = current_l.split(",")[0].strip()
    for raw in known_places or []:
        label = str(raw).strip()
        if not label:
            continue
        city = label.split(",")[0].strip()
        label_l = label.lower()
        city_l = city.lower()
        if label_l == current_l or city_l == current_city:
            continue
        names = {label_l}
        if len(city_l) >= 3:
            names.add(city_l)
        for name in names:
            pattern = r"\b" + re.escape(name) + r"\b"
            if re.search(pattern, draft_l):
                continue
            if re.search(pattern, model_l):
                return city or label
    return None


def validate_model_answer(
    raw: str,
    draft: DeskAnswer,
    *,
    known_places: list[str] | None = None,
    current_label: str = "",
    required_numbers: set[str] | None = None,
    required_facts: list[tuple[int, str, str]] | None = None,
    radar_grounded: bool | None = None,
) -> tuple[str, str, list[Citation]]:
    """Validate a model's rephrasing against the deterministic draft.

    Raises ValueError with a user-facing reason when the answer is rejected.
    """
    data = _parse_model_json(raw)
    headline = data.get("headline")
    explanation = data.get("explanation")
    citation_ids = data.get("citation_ids")
    if not isinstance(headline, str) or not headline.strip():
        raise ValueError("Model answer is missing a headline.")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("Model answer is missing an explanation.")
    if len(headline) > 180:
        raise ValueError("Model headline is too long.")
    if len(explanation) > 1800:
        raise ValueError("Model explanation is too long.")
    if len(explanation.strip()) < 20:
        raise ValueError("Model explanation is too short to explain the validated answer.")
    if not isinstance(citation_ids, list) or not all(isinstance(c, str) for c in citation_ids):
        raise ValueError("Model citation_ids must be a list of strings.")

    by_id = {c.id: c for c in draft.citations}
    unknown = [c for c in citation_ids if c not in by_id]
    if unknown:
        raise ValueError(f"Model cited an unknown source ID: {unknown[0]}")
    if draft.citations and not citation_ids:
        raise ValueError("Model answer cited no sources.")
    # Keep only the first occurrence and preserve model order.
    seen: set[str] = set()
    citations: list[Citation] = []
    for cid in citation_ids:
        if cid not in seen:
            seen.add(cid)
            citations.append(by_id[cid])

    combined = f"{headline}\n{explanation}"
    draft_lower = f"{draft.headline}\n{draft.text}".lower()
    combined_lower = combined.lower()
    # Never let a model invent a warning or escalation that the validated data does not contain.
    for match in _WARNING_CLAIM_RE.finditer(combined_lower):
        claim = match.group(0)
        if claim not in draft_lower:
            raise ValueError(
                "Model stated a warning or hazard claim that is not in the validated data."
            )
    # Radar metric claims are only allowed when live radar data is fresh and grounded.
    if radar_grounded is False and _RADAR_TERM_RE.search(combined_lower):
        if not _RADAR_TERM_RE.search(draft_lower):
            raise ValueError(
                "Model stated radar metric values while the radar feed is stale or offline."
            )
    allowed = extract_numbers(draft.headline) | extract_numbers(draft.text)
    invented = sorted(extract_numbers(combined) - allowed)
    if invented:
        raise ValueError(f"Model introduced a number not present in the validated data: {', '.join(invented[:4])}")
    omitted_required = sorted((required_numbers or set()) - extract_numbers(explanation))
    if omitted_required:
        raise ValueError(
            f"Model explanation omitted validated data values: {', '.join(omitted_required[:4])}"
        )
    for hour12, ampm, pop_text in required_facts or []:
        hour_pat = rf"\b{hour12}\s*{ampm}(?:\.?m\.?)?"
        pop_pat = rf"(?<![\d.]){re.escape(pop_text)}\s*%"
        tied = re.search(rf"(?:{pop_pat}[^\d]{{0,20}}{hour_pat})|(?:{hour_pat}\s*(?:[:=,;\-–—]|\bis\b|\bof\b|\bhas\b(?:\s+a)?|\bwith\b(?:\s+a)?)?\s*(?:a\s+)?(?:rain\s+)?(?:chance\s+)?(?:of\s+)?{pop_pat})", explanation, re.I | re.S)
        if not tied:
            raise ValueError(
                f"Model did not tie {pop_text}% to {hour12} {'PM' if ampm == 'P' else 'AM'} as validated."
            )

    wrong_place = _find_wrong_place(combined, known_places or [], current_label, f"{draft.headline}\n{draft.text}")
    if wrong_place:
        raise ValueError(f"Model referred to another location ({wrong_place}).")

    lower = explanation.lower()
    if draft.kind == "dry_window":
        if "not a guarantee" not in lower:
            raise ValueError("Model dropped the rain-chance caveat ('not a guarantee').")
    # Data-mode disclosure must survive rephrasing: never turn replay/cached/
    # stale/sample data into an unqualified live statement.
    draft_lower = f"{draft.headline}\n{draft.text}".lower()
    required_disclosures = []
    if "historical replay" in draft_lower or draft.kind == "gap":
        required_disclosures.append(("historical replay", ("historical replay", "replay", "archived")))
    if "sample data" in draft_lower:
        required_disclosures.append(("sample data", ("sample data", "sample mode", "not live", "fixture")))
    if "cached" in draft_lower or "stale" in draft_lower:
        required_disclosures.append(("cached/stale", ("cached", "stale")))
    if "offline" in draft_lower:
        required_disclosures.append(("offline", ("offline", "cached")))
    for label, tokens in required_disclosures:
        if not any(tok in lower for tok in tokens):
            raise ValueError(f"Model dropped the data-mode disclosure ({label}).")
    return headline.strip(), explanation.strip(), citations


class WeatherDesk:
    """Deterministic-first Weather Desk with optional local model explanation."""

    def __init__(self, adapter: AIAdapter | None = None, *, now_fn=utcnow):
        self.adapter = adapter
        self.now_fn = now_fn

    @property
    def tool_specs(self) -> list[dict]:
        tools = WeatherTools()
        return tools.specs()

    def cancel(self) -> None:
        if self.adapter is not None:
            self.adapter.cancel()

    def _tools_for(self, request: DeskRequest, now: datetime) -> WeatherTools:
        saved = list(request.saved_snapshots or [])
        if not saved and request.snapshot is not None:
            saved = [request.snapshot]
        return WeatherTools(
            snapshot=request.snapshot,
            alerts=request.alerts,
            cursor=request.cursor,
            pack=request.pack,
            selection=request.selection,
            now=now,
            supplemental=request.supplemental,
            saved_snapshots=saved,
            radar_summary=request.radar_summary,
            storm_cells=list(getattr(request, "storm_cells", None) or []),
            spc_risk=getattr(request, "spc_risk", None),
            spc_polygons=list(getattr(request, "spc_polygons", None) or []),
            alert_history=list(getattr(request, "alert_history", None) or []),
            weekly_summary=getattr(request, "weekly_summary", None),
            lightning_count=int(getattr(request, "lightning_count", 0) or 0),
            preset=request.preset,
            app_mode=request.app_mode,
            watch_impacts=list(getattr(request, "watch_impacts", None) or []),
            spc_outlooks=list(getattr(request, "spc_outlooks", None) or []),
            spc_mds=list(getattr(request, "spc_mds", None) or []),
            spc_watches=list(getattr(request, "spc_watches", None) or []),
            spc_lsrs=list(getattr(request, "spc_lsrs", None) or []),
            afd=getattr(request, "afd", None),
            radar_status=getattr(request, "radar_status", None),
            feed_status=getattr(request, "feed_status", None),
        )

    @staticmethod
    def _provider(request: DeskRequest) -> str:
        raw = (request.provider or "none").strip().lower()
        if raw == "none":
            return "none"
        raw = _PROVIDER_ALIASES.get(raw, raw)
        if raw in {"ollama", "lm_studio", "llama_server", "vllm", "openai_compatible"}:
            return raw
        return ""

    @staticmethod
    def _has_active_alerts(feed) -> bool:
        try:
            return feed is not None and feed.state == "active" and bool(feed.current_alerts())
        except Exception:  # noqa: BLE001 - malformed feed must not crash the desk
            return False

    def _build_adapter(self, request: DeskRequest, provider: str) -> AIAdapter:
        endpoint = request.ai_endpoint
        if endpoint is None:
            base = (request.ai_base_url or "").strip()
            if not base:
                if provider == "ollama":
                    base = request.ollama_url or os.environ.get("MIST_OLLAMA_URL") or default_ai_base_url("ollama")
                else:
                    base = request.lmstudio_url or os.environ.get("MIST_LMSTUDIO_URL") or default_ai_base_url(provider)
            endpoint = AIEndpointConfig(
                provider=provider, base_url=base, model=request.model, timeout=request.timeout,
            )
        elif request.model and not endpoint.model:
            endpoint = replace(endpoint, model=request.model)
        return make_adapter(endpoint, allow_lan=True)

    def _compute_draft(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> tuple[str, DeskAnswer]:
        kind = classify_intent(request.question)
        if kind == "alerts":
            draft = self._alerts_answer(request, tools, now)
        elif kind == "dry_window":
            draft = self._dry_answer(request, tools, now)
        elif kind == "gap":
            draft = self._gap_answer(request, tools, now)
        elif kind == "morning_brief":
            draft = self._morning_brief_answer(request, tools, now)
        elif kind == "storm_threat":
            draft = self._storm_threat_answer(request, tools, now)
        elif kind == "compare_locations":
            draft = self._compare_locations_answer(request, tools, now)
        elif kind == "weekly_summary":
            draft = self._weekly_summary_answer(request, tools, now)
        else:
            draft = self._general_answer(request, tools, now)
        return kind, draft

    def answer(self, request: DeskRequest) -> DeskAnswer:
        if request.stream_callback is not None:
            return self.answer_stream(request)
        start = time.monotonic()
        now = to_utc(request.now or self.now_fn())
        tools = self._tools_for(request, now)
        kind, draft = self._compute_draft(request, tools, now)

        if kind == "alerts":
            return replace(draft, elapsed_ms=_ms(start), kind="alerts")
        if kind == "weekly_summary":
            return replace(draft, elapsed_ms=_ms(start), kind="weekly_summary")

        raw_provider = (request.provider or "none").strip().lower()
        provider = self._provider(request)
        if raw_provider == "none" or provider == "none":
            return replace(draft, elapsed_ms=_ms(start))

        if not provider:
            return replace(
                draft, answer_source="deterministic_fallback",
                fallback_reason=f"Unknown model provider '{raw_provider}'; using the deterministic answer.",
                elapsed_ms=_ms(start),
            )
        # Official warnings bypass the model even inside brief/threat summaries.
        if kind in {"morning_brief", "storm_threat"} and self._has_active_alerts(request.alerts):
            return replace(
                draft, answer_source="deterministic", elapsed_ms=_ms(start),
                tool_trace=list(draft.tool_trace) + ["alerts_bypass_model"],
            )
        return self._ai_answer(request, draft, tools, now, start, provider)

    # ---- model enhancement --------------------------------------------
    def _ai_answer(self, request: DeskRequest, draft: DeskAnswer, tools: WeatherTools,
                   now: datetime, start: float, provider: str) -> DeskAnswer:
        raw = ""
        try:
            adapter = self.adapter or self._build_adapter(request, provider)
            model_name = (request.model or getattr(adapter, "model", "") or "").strip()
            if not model_name:
                raise AdapterError("No local model selected. Choose a model or turn the model off.")
            snapshot_data = build_snapshot(
                request.snapshot, request.alerts, request.cursor, request.selection, request.pack,
                now=now, max_hourly=24, max_daily=5,
            )
            messages = _prepare_messages(request.question, snapshot_data, draft)
            raw = adapter.chat(messages, timeout=request.timeout)
            current_label = request.snapshot.location.label if request.snapshot is not None else ""
            required_numbers: set[str] = set()
            required_facts: list[tuple[int, str, str]] = []
            if draft.kind == "dry_window" and draft.highlight_period_keys and request.snapshot is not None:
                keys = set(draft.highlight_period_keys)
                tz_name = request.snapshot.timezone or request.snapshot.location.timezone or "UTC"
                for p in request.snapshot.hourly:
                    if iso_utc(p.start) in keys and p.pop_percent is not None:
                        pop_text = _normalise_number(f"{float(p.pop_percent):g}")
                        required_numbers.add(pop_text)
                        local = to_local(p.start, tz_name)
                        hour12 = local.hour % 12 or 12
                        required_facts.append((hour12, "P" if local.hour >= 12 else "A", pop_text))
            headline, explanation, citations = validate_model_answer(
                raw, draft, known_places=request.known_places, current_label=current_label,
                required_numbers=required_numbers, required_facts=required_facts,
                radar_grounded=self._radar_grounded(request, tools),
            )
        except AdapterCancelled as exc:
            return replace(
                draft, answer_source="deterministic_fallback",
                fallback_reason=f"Model response cancelled; showing the deterministic answer. ({exc})",
                raw_model_text=raw, elapsed_ms=_ms(start),
            )
        except (AdapterError, ValueError, TimeoutError, OSError) as exc:
            return replace(
                draft, answer_source="deterministic_fallback",
                fallback_reason=f"{exc} Showing the deterministic answer with sources.",
                raw_model_text=raw, elapsed_ms=_ms(start),
            )
        except Exception as exc:  # noqa: BLE001 - never fail the desk on a model problem
            return replace(
                draft, answer_source="deterministic_fallback",
                fallback_reason=f"Model answer could not be used ({exc}); showing the deterministic answer.",
                raw_model_text=raw, elapsed_ms=_ms(start),
            )
        # Keep deterministic UI controls (highlight/period/scan links) even when
        # the model cites only the source. They are navigation, not model claims.
        cited_ids = {c.id for c in citations}
        for control in draft.citations:
            if control.action in {"show_periods", "select_period", "select_scan"} and control.id not in cited_ids:
                citations.append(control)
                cited_ids.add(control.id)
        return replace(
            draft,
            headline=headline,
            text=explanation,
            citations=citations,
            answer_source=provider,
            fallback_reason="",
            raw_model_text=raw,
            elapsed_ms=_ms(start),
        )

    @staticmethod
    def _radar_grounded(request: DeskRequest, tools: WeatherTools) -> bool:
        """Whether radar feed claims are grounded in fresh live data."""
        if str(getattr(request, "app_mode", "live")).lower() in {"replay", "demo"}:
            return False
        return tools._radar_grounded()

    def _validation_extras(self, request: DeskRequest, draft: DeskAnswer):
        current_label = request.snapshot.location.label if request.snapshot is not None else ""
        required_numbers: set[str] = set()
        required_facts: list[tuple[int, str, str]] = []
        if draft.kind == "dry_window" and draft.highlight_period_keys and request.snapshot is not None:
            keys = set(draft.highlight_period_keys)
            tz_name = request.snapshot.timezone or request.snapshot.location.timezone or "UTC"
            for p in request.snapshot.hourly:
                if iso_utc(p.start) in keys and p.pop_percent is not None:
                    pop_text = _normalise_number(f"{float(p.pop_percent):g}")
                    required_numbers.add(pop_text)
                    local = to_local(p.start, tz_name)
                    hour12 = local.hour % 12 or 12
                    required_facts.append((hour12, "P" if local.hour >= 12 else "A", pop_text))
        return required_numbers, required_facts, current_label

    def _merge_control_citations(self, draft: DeskAnswer, citations: list[Citation]) -> list[Citation]:
        cited_ids = {c.id for c in citations}
        for control in draft.citations:
            if control.action in {"show_periods", "select_period", "select_scan"} and control.id not in cited_ids:
                citations.append(control)
                cited_ids.add(control.id)
        return citations

    def answer_stream(self, request: DeskRequest) -> DeskAnswer:
        """Compute the deterministic answer first, then optionally stream a model rephrasing.

        Callback chunks: token chunks while the model streams; a ``reset`` chunk
        when the streamed text is rejected, cancelled or fails; a final ``done``
        chunk carrying the validated deterministic/model text. The invalid
        streamed text is never the returned answer.
        """
        start = time.monotonic()
        emit = request.stream_callback
        now = to_utc(request.now or self.now_fn())
        tools = self._tools_for(request, now)
        kind, draft = self._compute_draft(request, tools, now)

        def finish(answer: DeskAnswer) -> DeskAnswer:
            _emit(emit, AIStreamChunk(
                kind="done", text=answer.text, done=True,
                provider=answer.answer_source, model=request.model,
            ))
            return answer

        if kind == "alerts":
            return finish(replace(draft, elapsed_ms=_ms(start), kind="alerts", streamed=False))
        if kind == "weekly_summary":
            return finish(replace(draft, elapsed_ms=_ms(start), kind="weekly_summary", streamed=False))

        raw_provider = (request.provider or "none").strip().lower()
        provider = self._provider(request)
        if raw_provider == "none" or provider == "none":
            return finish(replace(draft, elapsed_ms=_ms(start), streamed=False))

        if not provider:
            fallback = replace(
                draft, answer_source="deterministic_fallback",
                fallback_reason=f"Unknown model provider '{raw_provider}'; using the deterministic answer.",
                elapsed_ms=_ms(start),
            )
            _emit(emit, AIStreamChunk(kind="reset", text="Using the deterministic answer with sources."))
            return finish(fallback)

        if kind in {"morning_brief", "storm_threat"} and self._has_active_alerts(request.alerts):
            final = replace(
                draft, answer_source="deterministic", elapsed_ms=_ms(start),
                tool_trace=list(draft.tool_trace) + ["alerts_bypass_model"],
            )
            return finish(final)

        raw_parts: list[str] = []
        seen_any = False

        def forward(chunk: AIStreamChunk) -> None:
            nonlocal seen_any
            if chunk.kind == "token" and chunk.text:
                seen_any = True
                raw_parts.append(chunk.text)
                _emit(emit, chunk)
            elif chunk.kind == "status":
                _emit(emit, chunk)
            # Adapter error chunks are terminal noise here: failed() emits the
            # single reset chunk with the user-facing reason and deterministic
            # fallback, so forwarding error as well would duplicate the notice.

        def failed(reason: str) -> DeskAnswer:
            final = replace(
                draft, answer_source="deterministic_fallback", fallback_reason=reason,
                raw_model_text="".join(raw_parts), elapsed_ms=_ms(start), streamed=seen_any,
            )
            _emit(emit, AIStreamChunk(
                kind="reset", text=f"Stopped — showing deterministic answer with sources. {reason}",
                provider=provider, model=request.model,
            ))
            return finish(final)

        try:
            adapter = self.adapter or self._build_adapter(request, provider)
            model_name = (request.model or getattr(adapter, "model", "") or "").strip()
            if not model_name:
                raise AdapterError("No local model selected. Choose a model or turn the model off.")
            snapshot_data = build_snapshot(
                request.snapshot, request.alerts, request.cursor, request.selection, request.pack,
                now=now, max_hourly=24, max_daily=5,
            )
            messages = _prepare_messages(request.question, snapshot_data, draft)
            if hasattr(adapter, "stream_chat"):
                raw = adapter.stream_chat(messages, timeout=request.timeout, callback=forward)
            else:
                raw = adapter.chat(messages, timeout=request.timeout)
                if raw and not seen_any:
                    raw_parts.append(raw)
                    _emit(emit, AIStreamChunk(kind="token", text=raw, provider=provider, model=model_name))
            required_numbers, required_facts, current_label = self._validation_extras(request, draft)
            headline, explanation, citations = validate_model_answer(
                raw, draft, known_places=request.known_places, current_label=current_label,
                required_numbers=required_numbers, required_facts=required_facts,
                radar_grounded=self._radar_grounded(request, tools),
            )
        except AdapterCancelled as exc:
            return failed(f"Model response cancelled; showing the deterministic answer. ({exc})")
        except (AdapterError, ValueError, TimeoutError, OSError) as exc:
            return failed(f"{exc} Showing the deterministic answer with sources.")
        except Exception as exc:  # noqa: BLE001 - never fail the desk on a model problem
            return failed(f"Model answer could not be used ({exc}); showing the deterministic answer.")

        citations = self._merge_control_citations(draft, citations)
        final = replace(
            draft, headline=headline, text=explanation, citations=citations,
            answer_source=provider, fallback_reason="", raw_model_text="".join(raw_parts),
            elapsed_ms=_ms(start), streamed=True,
        )
        return finish(final)

    # ---- deterministic dry window -------------------------------------
    def _dry_answer(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> DeskAnswer:
        snap = request.snapshot
        if snap is None:
            return DeskAnswer(
                headline="No forecast is loaded",
                text=(
                    "MIST has no forecast for a location yet. Choose a location and let the forecast refresh, "
                    "then ask again. No dry window is estimated without forecast periods."
                ),
                citations=[],
                answer_source="deterministic",
                kind="dry_window",
                tool_trace=["find_driest_two_hour_window:no_snapshot"],
            )
        try:
            result = tools.dry_window()
        except ToolError as exc:
            return DeskAnswer(
                headline="No forecast is loaded",
                text=f"{exc} No dry window is estimated without forecast periods.",
                citations=[],
                answer_source="deterministic",
                kind="dry_window",
                tool_trace=["find_driest_two_hour_window:error"],
            )
        sample = bool(getattr(snap.location, "sample", False) or snap.mode == "sample")
        url = result.source_url or _forecast_source_url(snap) or DEFAULT_ALERTS_URL
        source_label = "Sample hourly forecast fixture (not live)" if sample else "NWS hourly forecast"
        citations = [Citation(id="nws_hourly_forecast", label=source_label, url=url, action="open_url")]
        highlights: list[str] = []
        headline = result.headline
        text = result.explanation
        if sample:
            text = "Sample data, not a live forecast. " + text
        if result.status == "best" and result.best is not None:
            highlights = list(result.used_period_keys)
            best = result.best
            window = f"{_clock(best.start_local)}–{_clock(best.end_local)}"
            if highlights:
                citations.append(Citation(
                    id="highlight_window",
                    label=f"Show {window} in Today",
                    action="show_periods",
                    target=",".join(highlights),
                ))
                labels = [
                    best.start_local.strftime("%I %p").lstrip("0"),
                    (best.start_local.replace(minute=0, second=0, microsecond=0) + (best.end_local - best.start_local) / 2).strftime("%I %p").lstrip("0"),
                ]
                for idx, key in enumerate(highlights):
                    hour = labels[idx] if idx < len(labels) else f"period {idx + 1}"
                    citations.append(Citation(
                        id=f"period_{idx + 1}",
                        label=f"Select {hour} period",
                        action="select_period",
                        target=key,
                    ))
        else:
            if "not a guarantee" not in text.lower():
                text += " Forecast rain chances are probabilities, not a guarantee of dry conditions."
        return DeskAnswer(
            headline=headline,
            text=text,
            citations=citations,
            highlight_period_keys=highlights,
            answer_source="deterministic",
            kind="dry_window",
            tool_trace=["find_driest_two_hour_window", "get_forecast_periods"],
        )

    # ---- deterministic official alerts (never model-generated) ---------
    def _alerts_answer(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> DeskAnswer:
        snap = request.snapshot
        feed = request.alerts
        tz = (snap.timezone if snap is not None else None) or "UTC"
        trace = ["get_official_alerts", "alerts_bypass_model"]

        def result(headline: str, text: str, citations: list[Citation]) -> DeskAnswer:
            return DeskAnswer(
                headline=headline, text=text, citations=citations,
                answer_source="deterministic", kind="alerts", tool_trace=trace,
            )

        gov = Citation(id="nws_alerts", label="NWS alerts (weather.gov)", url=DEFAULT_ALERTS_URL, action="open_url")

        if feed is None or feed.state in {"loading", ""}:
            return result(
                "Alert feed unavailable",
                "Alert feed unavailable. This is not an all-clear. MIST has no current official alert data for this "
                "location. Check weather.gov or NOAA Weather Radio for official warnings.",
                [gov],
            )
        if feed.state == "unavailable":
            detail = feed.detail.strip() or "The NWS alert feed could not be reached."
            return result(
                "Alert feed unavailable",
                f"Alert feed unavailable: {detail} This is not an all-clear. MIST never treats missing alert "
                "coverage as 'no alerts'. Check weather.gov or NOAA Weather Radio for official warnings.",
                [gov],
            )
        if feed.state == "replay":
            return result(
                "Historical replay — alerts are not current",
                "This is a historical replay. Archived alerts are never treated as current warnings, and no "
                "current alert check is implied. For current warnings, leave replay and refresh the alert feed.",
                [gov],
            )
        if feed.state == "sample":
            current = feed.current_alerts()
            if current:
                return result(
                    "Sample alert fixtures — not current warnings",
                    f"Sample mode shows {len(current)} alert fixture(s) for design only. They are not current "
                    "warnings for any real location. Check weather.gov for real alerts.",
                    [gov],
                )
            return result(
                "Sample mode — official alerts are not checked",
                "The sample city is fixture data. MIST has not checked official alerts for any real location. "
                "This is not an all-clear. Check weather.gov for real alerts.",
                [gov],
            )

        current = feed.current_alerts()
        source_url = feed.url or NWS_ALERTS_API
        feed_citation = Citation(id="nws_alerts", label="NWS alerts feed", url=source_url, action="open_url")
        cached = bool(feed.provenance is not None and getattr(feed.provenance, "mode", "live") == "cached")
        stale = "Cached alert feed (stale). " if cached else ""

        if feed.state == "none" or not current:
            as_of = format_local(feed.fetched_at or feed.valid_at or now, tz, "%a %b %d, %Y %I:%M %p %Z").replace(" 0", " ")
            extra = ""
            if feed.alerts:
                extra = " The feed contained only cancelled or expired alerts; none are current."
            text = (
                f"{stale}No active alerts returned for this location as of {as_of}.{extra} "
                "Source: NWS alerts. This is not a guarantee of safety and does not replace official warning channels."
            )
            return result("No active alerts returned for this location", text, [feed_citation])

        alerts = current
        sender = alerts[0].sender_name or "issuing authority"
        if len(alerts) == 1:
            headline = f"Official alert: {alerts[0].event}"
        else:
            headline = f"{len(alerts)} active official alerts"
        parts: list[str] = []
        citations: list[Citation] = []
        for i, a in enumerate(alerts):
            authority = a.sender_name or "the issuing authority"
            expires = format_local(a.expires, tz, "%a %b %d, %I:%M %p %Z").replace(" 0", " ") if a.expires else "not stated in the alert"
            instruction = (a.instruction or "").strip() or "The alert did not include instruction text."
            parts.append(
                f"{a.event} issued by {authority}. Area: {a.area_desc or 'not stated'}. Expires: {expires}. "
                f"Original instruction: {instruction}"
            )
            citations.append(Citation(
                id=f"alert_{i + 1}_{a.source_id or 'official'}",
                label=f"Official source: {a.event} ({authority})",
                url=a.url or feed.url or DEFAULT_ALERTS_URL,
                action="open_url",
            ))
        text = (
            f"{stale}{' '.join(parts)} These are the issuing authority's original instructions. "
            "MIST does not issue, upgrade, downgrade, suppress or retime warnings. "
            "Official warnings bypass the AI guide. Source: NWS alerts."
        )
        return result(headline, text, citations)

    # ---- deterministic radar gap explanation ---------------------------
    def _gap_answer(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> DeskAnswer:
        gap = tools.explain_radar_gap()
        trace = ["explain_radar_gap"]
        if not gap.get("available"):
            return DeskAnswer(
                headline="No radar replay is loaded",
                text="Load the offline storm pack or open a radar scan, then select a point or slot and ask again. "
                     "No gap is guessed without radar data.",
                answer_source="deterministic", kind="gap", tool_trace=trace,
            )
        cur = gap.get("current_frame") or {}
        sel = gap.get("selection") or {}
        missing_frames = gap.get("missing_frames") or []
        citations: list[Citation] = []
        highlight_frame = ""

        # 1) A selected point outside coverage is the "gap" the user clicked.
        if sel.get("available") and sel.get("quality") == "outside_coverage" and not sel.get("missing_frame"):
            frame_id = sel.get("frame_id") or ""
            label = sel.get("frame_label") or frame_id
            highlight_frame = frame_id
            lat, lon, z = sel.get("lat"), sel.get("lon"), sel.get("z_km")
            coords = f"{lat:.3f}°, {lon:.3f}°" if isinstance(lat, (int, float)) and isinstance(lon, (int, float)) else "the selected point"
            height = f"{z:g} km MSL" if isinstance(z, (int, float)) else "the selected height"
            text = (
                f"At {coords}, {height}, the {label} scan has no radar gate or gridded estimate. "
                f"{sel.get('derivation') or 'No radar gate maps to this voxel.'} "
                "This is unknown space: it can sit above the highest beam, below the lowest beam, or between sampled tilts. "
                "MIST does not colour it and does not treat it as clear air. "
                f"Contributing scan: {sel.get('contributing_scan') or frame_id}. "
                "Use the citation to return to that scan and slice."
            )
            citations.append(Citation(
                id=f"select_scan_{frame_id}", label=f"Return to scan {label}",
                action="select_scan", target=frame_id,
            ))
            return DeskAnswer(
                headline="Outside radar coverage — unknown space, not clear air",
                text=text, citations=citations, highlight_frame_id=highlight_frame,
                answer_source="deterministic", kind="gap", tool_trace=trace + ["inspect_radar_selection"],
            )

        # 2) The cursor sits on an explicit missing slot.
        if cur.get("missing"):
            frame_id = cur.get("frame_id") or ""
            label = cur.get("label") or frame_id
            reason = cur.get("reason") or "No radar frame is bundled for this slot."
            highlight_frame = frame_id
            text = (
                f"The {label} slot is explicitly marked missing. {reason} "
                "MIST does not smooth, copy or interpolate a neighboring scan into this slot, so no observation is shown. "
                "Step to the next available scan to see real data; unknown space is not clear air."
            )
            citations.append(Citation(
                id=f"select_scan_{frame_id}", label=f"Return to gap slot {label}",
                action="select_scan", target=frame_id,
            ))
            idx = next((i for i, f in enumerate(request.cursor.frames) if f.frame_id == frame_id), -1) if request.cursor else -1
            if idx >= 0:
                later = [f for f in request.cursor.frames[idx + 1:] if not f.missing]
                if later:
                    nxt = later[0]
                    citations.append(Citation(
                        id=f"select_scan_{nxt.frame_id}", label=f"Go to next available scan {nxt.label}",
                        action="select_scan", target=nxt.frame_id,
                    ))
            return DeskAnswer(
                headline="This slot is a gap in the offline pack",
                text=text, citations=citations, highlight_frame_id=highlight_frame,
                answer_source="deterministic", kind="gap", tool_trace=trace,
            )

        # 3) Present frame: explain missing slots generally and any selected point.
        if cur.get("frame_id"):
            highlight_frame = cur["frame_id"]
            citations.append(Citation(
                id=f"select_scan_{cur['frame_id']}", label=f"Return to scan {cur.get('label') or cur['frame_id']}",
                action="select_scan", target=cur["frame_id"],
            ))
        if missing_frames:
            m = missing_frames[0]
            text = (
                f"This replay has an explicit gap at {m.get('label')}. {m.get('reason') or 'That frame is not bundled.'} "
                "MIST leaves the slot blank instead of filling it from neighboring scans. "
            )
            citations.append(Citation(
                id=f"select_scan_{m.get('frame_id', 'missing')}", label=f"Show missing slot {m.get('label')}",
                action="select_scan", target=m.get("frame_id", ""),
            ))
        else:
            text = "This replay sequence has no missing time slots. "
        text += (
            "Blank cells inside a frame are voxels with no mapped radar gate; they are unknown space, not clear air. "
            "Use the citation to return to the scan and slice."
        )
        if sel.get("available"):
            value = f" ({sel.get('dbz')} dBZ)" if sel.get("dbz") is not None else ""
            text = (
                f"The selected point at {sel.get('z_km'):g} km MSL is {str(sel.get('quality_label', '')).lower()}{value}: "
                f"{sel.get('derivation')} " + text
            ) if isinstance(sel.get("z_km"), (int, float)) else text
        return DeskAnswer(
            headline="Why the replay or volume has a gap",
            text=text, citations=citations, highlight_frame_id=highlight_frame,
            answer_source="deterministic", kind="gap", tool_trace=trace,
        )

    # ---- deterministic general summary ---------------------------------
    def _general_answer(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> DeskAnswer:
        snap = request.snapshot
        if snap is None:
            return DeskAnswer(
                headline="No weather data is loaded",
                text="MIST has no forecast for a location yet. Choose a location and refresh, or open the offline storm replay. "
                     "I will not guess conditions without data.",
                answer_source="deterministic", kind="general",
                tool_trace=["get_forecast_periods:no_snapshot", "get_official_alerts"],
            )
        tz = snap.timezone or "UTC"
        loc = snap.location.label
        sample = bool(getattr(snap.location, "sample", False) or snap.mode == "sample")
        mode_note = "Sample data, not live conditions. " if sample else ""
        parts: list[str] = [f"{loc}: "]
        citations: list[Citation] = []
        trace = ["get_forecast_periods"]

        forecast_url = _forecast_source_url(snap)
        if forecast_url:
            citations.append(Citation(id="nws_hourly_forecast", label="NWS hourly forecast" if not sample else "Sample forecast fixture", url=forecast_url, action="open_url"))

        obs = snap.current
        obs_state = snap.observation_status.state
        if obs is not None:
            temp = f"{obs.temperature_f:g}°F" if obs.temperature_f is not None else "temperature not provided"
            desc = obs.text_description or "conditions not described"
            observed = format_local(obs.timestamp, tz, "%I:%M %p %Z").replace(" 0", " ")
            parts.append(f"Current conditions at station {obs.station_id} ({obs.station_name}): {temp}, {desc}, observed {observed}. ")
            if obs.feels_like_f is not None and obs.feels_like_basis:
                parts.append(f"{obs.feels_like_basis} {obs.feels_like_f:.0f}°F. ")
        else:
            parts.append(f"No current observation is available ({obs_state}); forecast data is reported separately. ")

        fs = snap.forecast_status.state
        periods = [p for p in sorted(snap.hourly, key=lambda p: p.start) if p.end > now]
        if not periods and snap.hourly:
            periods = sorted(snap.hourly, key=lambda p: p.start)
        if fs in {"fresh", "sample", "stale"} and periods:
            periods = periods[:8]
            first = periods[0]
            start_lbl = format_local(first.start, tz, "%a %b %d, %I:%M %p %Z").replace(" 0", " ")
            deg = f"{first.temperature_f:g}°F" if first.temperature_f is not None else "temperature not provided"
            pop = f"{first.pop_percent:g}% rain chance" if first.pop_percent is not None else "rain chance not provided"
            parts.append(f"Next forecast period ({start_lbl}): {deg}, {first.short_forecast or 'no description'}, {pop}. ")

            shift_note = ""
            base_pop = first.pop_percent
            for p in periods[1:]:
                if p.pop_percent is not None and p.pop_percent >= 20 and (base_pop is None or p.pop_percent >= base_pop + 15):
                    shift_note = (
                        f"Next rain shift: rain chance rises to {p.pop_percent:g}% at "
                        f"{format_local(p.start, tz, '%a %b %d, %I:%M %p %Z').replace(' 0', ' ')} "
                        f"({p.short_forecast or 'forecast period'}). "
                    )
                    break
            if not shift_note:
                base_wind = first.wind_speed_mph
                for p in periods[1:]:
                    wind = p.wind_gust_mph if p.wind_gust_mph is not None else p.wind_speed_mph
                    if wind is not None and wind >= 15 and (base_wind is None or wind >= base_wind + 8):
                        kind_word = "Gusts" if p.wind_gust_mph is not None else "Wind"
                        shift_note = (
                            f"Next wind shift: {kind_word.lower()} reach {wind:g} mph at "
                            f"{format_local(p.start, tz, '%a %b %d, %I:%M %p %Z').replace(' 0', ' ')}. "
                        )
                        break
            if not shift_note:
                shift_note = "No marked shift in rain chance or wind appears in the next few forecast periods. "
            parts.append(shift_note)
            peaks = [p for p in periods if p.pop_percent is not None]
            if peaks:
                top = max(peaks, key=lambda p: p.pop_percent)
                parts.append(f"Highest rain chance in this short window: {top.pop_percent:g}% at {format_local(top.start, tz, '%I %p').lstrip('0')}. ")
        else:
            state = fs if fs not in {"fresh", "sample"} else "unavailable"
            detail = snap.forecast_status.detail.strip()
            parts.append(f"The hourly forecast is {state}{': ' + detail if detail else ''}. ")

        # Alerts: always state the feed condition independently.
        alert_feed = request.alerts
        if alert_feed is None:
            parts.append("Alert feed unavailable; that is not an all-clear. ")
            citations.append(Citation(id="nws_alerts", label="NWS alerts (weather.gov)", url=DEFAULT_ALERTS_URL, action="open_url"))
        elif alert_feed.state == "active":
            current = alert_feed.current_alerts()
            if current:
                parts.append(f"{len(current)} active official alert(s): {', '.join(a.event for a in current)}. Follow the issuing authority's original instructions. ")
                for i, a in enumerate(current):
                    citations.append(Citation(
                        id=f"alert_{i + 1}_{a.source_id or 'official'}",
                        label=f"Official source: {a.event} ({a.sender_name or 'issuing authority'})",
                        url=a.url or alert_feed.url or DEFAULT_ALERTS_URL, action="open_url",
                    ))
            else:
                parts.append("No active alerts are current in the alert feed. ")
        elif alert_feed.state == "none":
            parts.append("No active alerts returned for this location in the alert feed. ")
            citations.append(Citation(id="nws_alerts", label="NWS alerts feed", url=alert_feed.url or NWS_ALERTS_API, action="open_url"))
        elif alert_feed.state == "replay":
            parts.append("Historical replay: archived alerts are never current. ")
        elif alert_feed.state == "sample":
            parts.append("Sample mode: official alerts are not checked for any real location. ")
        else:
            parts.append("Alert feed unavailable; that is not an all-clear. ")
            citations.append(Citation(id="nws_alerts", label="NWS alerts (weather.gov)", url=DEFAULT_ALERTS_URL, action="open_url"))
        trace.append("get_official_alerts")
        return DeskAnswer(
            headline=f"{loc} — weather summary" + (" (sample data)" if sample else ""),
            text=mode_note + "".join(parts).strip(),
            citations=citations,
            answer_source="deterministic", kind="general", tool_trace=trace,
        )

    # ---- deterministic quick-action answers ---------------------------
    @staticmethod
    def _disclosure(request: DeskRequest) -> str:
        if str(request.app_mode or "").lower() in {"replay", "demo"}:
            return "Historical replay mode: archived data, not current live weather. "
        snap = request.snapshot
        if snap is None:
            return ""
        if bool(getattr(snap.location, "sample", False)) or (snap.mode or "").lower() == "sample":
            return "Sample data, not a live forecast. "
        fs = snap.forecast_status.state
        if fs == "stale" or (snap.mode or "").lower() == "cached" or request.alerts is not None and getattr(request.alerts, "state", "") == "stale":
            return "Cached data (stale). "
        if fs == "unavailable" and snap.current is None:
            return "Weather data unavailable. "
        return ""

    def _alert_sentence(self, feed, tz: str, now: datetime) -> tuple[str, list[Citation]]:
        gov = Citation(id="nws_alerts", label="NWS alerts (weather.gov)", url=DEFAULT_ALERTS_URL, action="open_url")
        if feed is None:
            return "Alert feed unavailable; this is not an all-clear. ", [gov]
        if feed.state in {"loading", ""}:
            return "Alert feed is still loading; no all-clear is implied. ", [gov]
        if feed.state == "unavailable":
            return "Alert feed unavailable; this is not an all-clear. ", [gov]
        if feed.state == "replay":
            return "Historical replay: archived alerts are never current. ", [gov]
        if feed.state == "sample":
            return "Sample mode: official alerts are not checked for any real location. ", [gov]
        current = feed.current_alerts()
        if current:
            parts = []
            cites = []
            for i, a in enumerate(current):
                expires = format_local(a.expires, tz, "%a %b %d, %I:%M %p %Z").replace(" 0", " ") if a.expires else "expiry not stated"
                authority = a.sender_name or "issuing authority"
                parts.append(
                    f"{a.event} issued by {authority}; expires {expires}. "
                    f"Original instruction: {a.instruction.strip() or 'not included in the alert'}."
                )
                cites.append(Citation(
                    id=f"alert_{i + 1}_{a.source_id or 'official'}",
                    label=f"Official source: {a.event} ({authority})",
                    url=a.url or feed.url or DEFAULT_ALERTS_URL, action="open_url",
                ))
            return " ".join(parts) + " Official warnings bypass the AI guide. ", cites
        if feed.state == "none":
            as_of = format_local(feed.fetched_at or feed.valid_at or now, tz, "%a %b %d, %I:%M %p %Z").replace(" 0", " ")
            return f"No active alerts returned for this location as of {as_of}. This is not a guarantee of safety. ", [
                Citation(id="nws_alerts", label="NWS alerts feed", url=feed.url or NWS_ALERTS_API, action="open_url")
            ]
        return "Alert feed state is unknown; this is not an all-clear. ", [gov]

    def _morning_brief_answer(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> DeskAnswer:
        snap = request.snapshot
        tz = (snap.timezone if snap is not None else "UTC") or "UTC"
        disclosure = self._disclosure(request)
        citations: list[Citation] = []
        trace = ["get_current_conditions", "get_forecast_periods", "get_daily_forecast", "get_official_alerts"]
        parts: list[str] = []
        if snap is None:
            parts.append("No weather snapshot is loaded, so there is no morning brief data to report. ")
            headline = "Morning brief — no weather data loaded"
        else:
            loc = snap.location.label
            headline = f"Morning brief — {loc}"
            obs = tools.get_current_conditions()
            if obs.get("available"):
                temp = f"{obs['temperature_f']:g}°F" if obs.get("temperature_f") is not None else "temperature not provided"
                feels = f", feels like {obs['feels_like_f']:g}°F" if obs.get("feels_like_f") is not None else ""
                dew = f", dew point {obs['dewpoint_f']:g}°F" if obs.get("dewpoint_f") is not None else ""
                wind = f", wind {obs['wind_speed_mph']:g} mph" if obs.get("wind_speed_mph") is not None else ""
                desc = obs.get("text_description") or "conditions not described"
                parts.append(
                    f"Current conditions at {obs.get('station_id')} ({obs.get('station_name')}): {temp}{feels}{dew}{wind}, {desc}; "
                    f"observed {obs.get('timestamp_local')}. "
                )
            else:
                parts.append(f"No current observation is available ({obs.get('observation_state')}); values are not guessed. ")

            daily = tools.get_daily_forecast(limit=1)
            if daily.get("available") and daily.get("days"):
                d = daily["days"][0]
                hi = f"{d['temperature_f']:g}°F" if d.get("temperature_f") is not None else "temperature not provided"
                pop = f", {d['pop_percent']:g}% rain chance" if d.get("pop_percent") is not None else ""
                parts.append(f"Today ({d.get('name')}): {d.get('short_forecast') or 'no description'}, high {hi}{pop}. ")

            periods = tools.get_forecast_periods(limit=12)
            if periods:
                first = periods[0]
                when = first["start_local"]
                temp = f"{first['temperature_f']:g}°F" if first.get("temperature_f") is not None else "temperature not provided"
                pop = f"{first['pop_percent']:g}% rain chance" if first.get("pop_percent") is not None else "rain chance not provided"
                parts.append(f"Next period ({when}): {temp}, {first.get('short_forecast') or 'no description'}, {pop}. ")
                pops = [p for p in periods if p.get("pop_percent") is not None]
                if pops:
                    peak = max(pops, key=lambda p: p["pop_percent"])
                    parts.append(f"Highest rain chance in the next 12 hours: {peak['pop_percent']:g}% at {peak['start_local']}. ")
                winds = [p for p in periods if (p.get("wind_gust_mph") or p.get("wind_speed_mph")) is not None]
                if winds:
                    peakw = max(winds, key=lambda p: p.get("wind_gust_mph") or p.get("wind_speed_mph") or 0)
                    wval = peakw.get("wind_gust_mph") if peakw.get("wind_gust_mph") is not None else peakw.get("wind_speed_mph")
                    wlabel = "gust" if peakw.get("wind_gust_mph") is not None else "wind"
                    parts.append(f"Strongest {wlabel} in the next 12 hours: {wval:g} mph at {peakw['start_local']}. ")
            else:
                parts.append(f"Hourly forecast is {snap.forecast_status.state or 'unavailable'}; no hourly detail is estimated. ")

            alert_text, alert_cites = self._alert_sentence(request.alerts, tz, now)
            parts.append(alert_text)
            citations.extend(alert_cites)

            sup = tools.get_supplemental_metrics()
            if sup.get("available"):
                bits = []
                if sup.get("us_aqi") is not None:
                    bits.append(f"US AQI {sup['us_aqi']}")
                if sup.get("uv_index") is not None:
                    bits.append(f"UV index {sup['uv_index']:g}")
                if sup.get("sunrise") and sup.get("sunset"):
                    bits.append(f"sunrise {sup['sunrise']}, sunset {sup['sunset']}")
                if sup.get("precip_24h_in") is not None:
                    bits.append(f"24-hour precipitation {sup['precip_24h_in']:g} in")
                if bits:
                    stale_note = " (cached/stale)" if sup.get("stale") else ""
                    parts.append(f"Supplemental ({sup.get('source_tag')}{stale_note}): " + ", ".join(bits) + ". ")
                    citations.append(Citation(
                        id="supplemental_open_meteo", label=f"Supplemental data ({sup.get('source_tag')})",
                        url=sup.get("source_url") or "https://open-meteo.com/", action="open_url",
                    ))
            url = _forecast_source_url(snap)
            if url:
                sample = bool(getattr(snap.location, "sample", False) or snap.mode == "sample")
                citations.insert(0, Citation(
                    id="nws_hourly_forecast",
                    label="Sample forecast fixture" if sample else ("Open-Meteo forecast" if "open-meteo" in url else "NWS hourly forecast"),
                    url=url, action="open_url",
                ))
            radar = tools.summarize_live_radar()
            if radar.get("available"):
                trace.append("summarize_live_radar")
                max_dbz = radar.get("max_dbz")
                parts.append(
                    f"Live radar summary: station {radar.get('station') or 'unknown'}, scan {radar.get('scan_time') or 'time not reported'}"
                    + (f", max {max_dbz:g} dBZ" if isinstance(max_dbz, (int, float)) else "")
                    + (", cached/stale" if radar.get("stale") else "") + ". "
                )
            spc_sentence, spc_trace = self._spc_sentence(tools)
            if spc_sentence:
                parts.append(spc_sentence)
                trace.extend(spc_trace)
            cells_sentence, cells_trace = self._cells_sentence(tools)
            if cells_sentence:
                parts.append(cells_sentence)
                trace.extend(cells_trace)
        citations = _dedupe_citations(citations)
        return DeskAnswer(
            headline=headline,
            text=(disclosure + "".join(parts)).strip(),
            citations=citations,
            answer_source="deterministic", kind="morning_brief", tool_trace=trace,
            disclosure=disclosure.strip(),
        )

    @staticmethod
    def _spc_sentence(tools: WeatherTools) -> tuple[str, list[str]]:
        try:
            outlook = tools.get_spc_outlook()
        except Exception:
            return "", []
        if not outlook.get("available"):
            return "", []
        bits = []
        if outlook.get("day1_label"):
            bits.append(f"Day 1 {outlook['day1_label']}")
        if outlook.get("day2_label"):
            bits.append(f"Day 2 {outlook['day2_label']}")
        tags = outlook.get("active_prob_tags") or []
        text = "Official NOAA SPC outlook for this location: " + ", ".join(bits or ["no categorical risk"])
        if tags:
            text += " (probabilities: " + ", ".join(str(t) for t in tags) + ")"
        return text + ". ", ["get_spc_outlook"]

    @staticmethod
    def _cells_sentence(tools: WeatherTools) -> tuple[str, list[str]]:
        try:
            data = tools.get_tracked_storm_cells()
        except Exception:
            return "", []
        cells = data.get("cells") or []
        if not data.get("available") or not cells:
            return "", []
        parts = []
        for cell in cells[:3]:
            bits = [f"{cell.get('cell_id') or 'cell'} peak {cell.get('peak_dbz'):g} dBZ"
                    if isinstance(cell.get("peak_dbz"), (int, float)) else f"{cell.get('cell_id') or 'cell'}"]
            if isinstance(cell.get("echo_top_km"), (int, float)):
                bits.append(f"echo top {cell['echo_top_km']:g} km")
            if isinstance(cell.get("speed_mph"), (int, float)):
                bits.append(f"moving {cell.get('heading_deg', 0):g}° at {cell['speed_mph']:g} mph")
            if cell.get("eta_minutes") is not None:
                bits.append(f"ETA {cell['eta_minutes']:g} min")
            if cell.get("closest_approach_nm") is not None:
                bits.append(f"closest approach {cell['closest_approach_nm']:g} NM")
            parts.append(", ".join(bits))
        n = len(cells)
        text = f"Tracked storm cell{'s' if n != 1 else ''} ({n}): " + "; ".join(parts)
        ltg = data.get("lightning_count")
        if isinstance(ltg, (int, float)) and ltg > 0:
            text += f". Recent lightning strikes in range: {int(ltg)}"
        return text + ". ", ["get_tracked_storm_cells"]

    def _storm_threat_answer(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> DeskAnswer:
        snap = request.snapshot
        tz = (snap.timezone if snap is not None else "UTC") or "UTC"
        disclosure = self._disclosure(request)
        citations: list[Citation] = []
        parts: list[str] = []
        trace = ["get_official_alerts", "get_forecast_periods", "summarize_live_radar"]
        alert_text, alert_cites = self._alert_sentence(request.alerts, tz, now)
        parts.append(alert_text)
        citations.extend(alert_cites)
        if snap is not None:
            loc = snap.location.label
            headline = f"Storm threat check — {loc}"
            periods = tools.get_forecast_periods(limit=12)
            if periods:
                pops = [p for p in periods if p.get("pop_percent") is not None]
                if pops:
                    peak = max(pops, key=lambda p: p["pop_percent"])
                    parts.append(
                        f"Highest rain chance in the next 12 hours: {peak['pop_percent']:g}% at {peak['start_local']} "
                        f"({peak.get('short_forecast') or 'forecast period'}). "
                    )
                else:
                    parts.append("No populated rain-chance values are available in the next 12 hours; this is not a zero risk. ")
                winds = [p for p in periods if (p.get("wind_gust_mph") or p.get("wind_speed_mph")) is not None]
                if winds:
                    peakw = max(winds, key=lambda p: p.get("wind_gust_mph") or p.get("wind_speed_mph") or 0)
                    wval = peakw.get("wind_gust_mph") if peakw.get("wind_gust_mph") is not None else peakw.get("wind_speed_mph")
                    wlabel = "Gusts" if peakw.get("wind_gust_mph") is not None else "Wind"
                    parts.append(f"{wlabel} reach {wval:g} mph at {peakw['start_local']}. ")
            else:
                parts.append("No hourly forecast is available; severe potential is not estimated without data. ")
            url = _forecast_source_url(snap)
            if url:
                citations.append(Citation(
                    id="nws_hourly_forecast",
                    label="Sample forecast fixture" if bool(getattr(snap.location, "sample", False) or snap.mode == "sample") else "Forecast source",
                    url=url, action="open_url",
                ))
        else:
            headline = "Storm threat check — no weather snapshot loaded"
            parts.append("No forecast snapshot is loaded, so storm potential is not estimated. ")

        radar = tools.summarize_live_radar()
        if radar.get("available"):
            max_dbz = radar.get("max_dbz")
            cell_count = radar.get("cell_count")
            rparts = [f"station {radar.get('station') or 'unknown'}", f"scan {radar.get('scan_time') or 'time not reported'}"]
            if isinstance(max_dbz, (int, float)):
                rparts.append(f"max reflectivity {max_dbz:g} dBZ")
            if isinstance(cell_count, (int, float)):
                rparts.append(f"{cell_count:g} cell(s)")
            if radar.get("stale"):
                rparts.append("cached/stale")
            parts.append("Live radar summary: " + ", ".join(rparts) + ". ")
            if radar.get("source"):
                parts.append(f"Radar source: {radar['source']}. ")
        else:
            parts.append("Live radar summary is unavailable; MIST does not fabricate radar cells or dBZ values. ")
        spc_sentence, spc_trace = self._spc_sentence(tools)
        if spc_sentence:
            parts.append(spc_sentence)
            trace.extend(spc_trace)
        cells_sentence, cells_trace = self._cells_sentence(tools)
        if cells_sentence:
            parts.append(cells_sentence)
            trace.extend(cells_trace)
        citations = _dedupe_citations(citations)
        return DeskAnswer(
            headline=headline,
            text=(disclosure + "".join(parts)).strip(),
            citations=citations,
            answer_source="deterministic", kind="storm_threat", tool_trace=trace,
            disclosure=disclosure.strip(),
        )

    def _weekly_summary_answer(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> DeskAnswer:
        disclosure = self._disclosure(request)
        trace = ["get_weekly_severe_summary"]
        try:
            data = tools.get_weekly_severe_summary()
        except Exception as exc:  # noqa: BLE001 - deterministic answer must not crash
            loc = request.snapshot.location.label if request.snapshot is not None else "the active location"
            return DeskAnswer(
                headline=f"Weekly severe-weather summary — {loc}",
                text=(disclosure + f"Weekly summary is unavailable: {exc}"),
                answer_source="deterministic", kind="weekly_summary", tool_trace=trace,
                disclosure=disclosure.strip(),
            )
        loc = data.get("location") or (request.snapshot.location.label if request.snapshot is not None else "active location")
        narrative = data.get("narrative") or "No weekly summary data is available."
        citations: list[Citation] = []
        sources = list(data.get("sources") or [])
        if any("SPC" in s for s in sources):
            citations.append(Citation(
                id="spc_weekly_outlook", label="NOAA SPC convective outlook",
                url="https://www.spc.noaa.gov/", action="open_url",
            ))
        if any("NWS" in s or "alert" in s.lower() for s in sources):
            citations.append(Citation(
                id="nws_weekly_alerts", label="NOAA NWS alerts",
                url=DEFAULT_ALERTS_URL, action="open_url",
            ))
        if any("storm-cell" in s for s in sources):
            citations.append(Citation(
                id="mist_weekly_cells", label="NOAA NEXRAD / MIST storm-cell tracker",
                url="https://www.weather.gov/", action="open_url",
            ))
        warnings = int(data.get("warnings_count") or 0)
        watches = int(data.get("watches_count") or 0)
        headline = (
            f"Weekly severe-weather summary — {loc}"
            if data.get("has_data")
            else f"Weekly severe-weather summary — {loc} (no recorded events)"
        )
        detail = narrative
        if data.get("has_data") and (warnings or watches or data.get("advisories_count")):
            detail += (
                f" Totals: {warnings} warning(s), {watches} watch(es), "
                f"{int(data.get('advisories_count') or 0)} advisory(ies); "
                f"{int(data.get('storm_cells_tracked') or 0)} tracked storm cell(s)."
            )
        citations = _dedupe_citations(citations)
        return DeskAnswer(
            headline=headline,
            text=(disclosure + detail).strip(),
            citations=citations,
            answer_source="deterministic", kind="weekly_summary", tool_trace=trace,
            disclosure=disclosure.strip(),
        )

    def _compare_locations_answer(self, request: DeskRequest, tools: WeatherTools, now: datetime) -> DeskAnswer:
        disclosure = self._disclosure(request)
        data = tools.compare_saved_locations()
        entries = data.get("entries") or []
        trace = ["compare_saved_locations"]
        citations: list[Citation] = []
        if not entries:
            return DeskAnswer(
                headline="No saved locations to compare",
                text=(disclosure + "No saved-location snapshots are loaded, so there is nothing to compare. "
                      "Add locations in the saved location manager and refresh them first."),
                answer_source="deterministic", kind="compare_locations", tool_trace=trace,
                disclosure=disclosure.strip(),
            )
        parts: list[str] = []
        available = 0
        for i, e in enumerate(entries):
            label = e.get("label") or "Saved location"
            if not e.get("available"):
                parts.append(f"{label}: no snapshot loaded — not compared ({e.get('reason') or 'missing data'}). ")
                continue
            available += 1
            temp = f"{e['temperature_f']:g}°F" if e.get("temperature_f") is not None else "temperature not provided"
            feels = f", feels like {e['feels_like_f']:g}°F" if e.get("feels_like_f") is not None else ""
            cond = e.get("short_forecast") or "conditions not described"
            pop = f", {e['next_pop_percent']:g}% rain chance" if e.get("next_pop_percent") is not None else ""
            next_at = e.get("next_period_start") or "next period time not reported"
            mode_note = e.get("disclosure") or ""
            parts.append(
                f"{label}: {temp}{feels}, {cond}; next period {next_at}{pop}; "
                f"forecast {e.get('forecast_state')}, observation {e.get('observation_state')}. "
                + (f"{mode_note} " if mode_note else "")
            )
            if e.get("forecast_url"):
                citations.append(Citation(
                    id=f"forecast_{i + 1}", label=f"Forecast source: {label}",
                    url=e["forecast_url"], action="open_url",
                ))
        parts.append(f"Compared {available} saved location snapshot(s); missing snapshots are never estimated.")
        citations = _dedupe_citations(citations)
        return DeskAnswer(
            headline=f"Saved city comparison ({available} available)",
            text=(disclosure + "".join(parts)).strip(),
            citations=citations,
            answer_source="deterministic", kind="compare_locations", tool_trace=trace,
            disclosure=disclosure.strip(),
        )


def _dedupe_citations(citations: list[Citation]) -> list[Citation]:
    seen: set[str] = set()
    out: list[Citation] = []
    for c in citations:
        if c.id in seen:
            continue
        seen.add(c.id)
        out.append(c)
    return out
