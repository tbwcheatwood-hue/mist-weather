"""NWS alert parsing and lifecycle rules, independent of the AI layer.

Rules:
  * Active alerts are official NWS records. MIST never edits them.
  * Cancel wins over every other lifecycle label.
  * An alert past its expires/ends time is expired, even if it was an update.
  * An Alert with references to an earlier alert is shown as updated.
  * Replay alerts are historical only and are never current warnings.
  * A failed feed is ``unavailable``, never ``none``. Only a successful empty
    feed may say "No active alerts returned for this location as of ...".
  * Alerts without geometry still parse and display.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Iterable

from ..contracts import AlertFeed, DataProvenance, OfficialAlert, WarningSeverityTag
from ..util import format_age, format_utc, iso_utc, parse_time, stable_id, to_utc, utcnow

NWS_ALERTS_URL = "https://api.weather.gov/alerts/active"
NWS_ALERT_ATTRIBUTION = "NOAA National Weather Service official alerts (api.weather.gov)."
_URN_RE = re.compile(r"^urn:oid:", re.IGNORECASE)


def _props(feature: dict[str, Any]) -> dict[str, Any]:
    if isinstance(feature, dict) and isinstance(feature.get("properties"), dict):
        return feature["properties"]
    return feature if isinstance(feature, dict) else {}


def _feature_geometry(feature: dict[str, Any]) -> dict[str, Any] | None:
    geom = feature.get("geometry") if isinstance(feature, dict) else None
    if not isinstance(geom, dict) or not geom.get("type"):
        return None
    gtype = str(geom.get("type") or "")
    if gtype == "GeometryCollection":
        geoms = geom.get("geometries")
        if isinstance(geoms, list) and len(geoms) > 0:
            return geom
        return None
    if geom.get("coordinates") is None:
        return None
    # An empty coordinate list carries no usable polygon; keep it as None.
    coords = geom.get("coordinates")
    if isinstance(coords, list) and len(coords) == 0:
        return None
    return geom


def _alert_id_and_url(raw: Any, props: dict[str, Any]) -> tuple[str, str]:
    text = str(raw or "").strip()
    if not text:
        fallback = stable_id("alert", props.get("event", ""), props.get("sent", ""), props.get("areaDesc", ""))
        return fallback, f"https://api.weather.gov/alerts/{fallback}"
    if text.startswith("http://") or text.startswith("https://"):
        url = text
        ident = text.rstrip("/").rsplit("/", 1)[-1]
    elif _URN_RE.match(text):
        ident = text
        url = f"https://api.weather.gov/alerts/{text}"
    else:
        ident = text
        url = f"https://api.weather.gov/alerts/{text}"
    return ident, url


def _normalise_references(raw: Any) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return refs
    for item in raw:
        if isinstance(item, dict):
            refs.append(dict(item))
        elif isinstance(item, str) and item.strip():
            refs.append({"identifier": item.strip()})
    return refs


def classify_lifecycle(alert: OfficialAlert, now: datetime | None = None) -> str:
    """Classify one parsed alert as active, updated, cancelled, expired or replay."""
    if alert.lifecycle == "historical_replay":
        return "historical_replay"
    now_utc = to_utc(now or utcnow())
    if alert.message_type.strip().lower() == "cancel":
        return "cancelled"
    expiry = alert.expires or alert.ends
    if expiry is not None and to_utc(expiry) <= now_utc:
        return "expired"
    if alert.ends is not None and alert.expires is not None and to_utc(alert.ends) <= now_utc:
        return "expired"
    if alert.message_type.strip().lower() == "update" or alert.references:
        return "updated"
    return "active"


def _parameters_dict(props: dict[str, Any]) -> dict[str, str]:
    raw = props.get("parameters")
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, (list, tuple)):
                text = " ".join(str(v) for v in value if v is not None)
            else:
                text = str(value or "")
            out[str(key).strip().lower()] = text.strip()
    return out


def parse_warning_tags(source: OfficialAlert | dict[str, Any] | str | None) -> WarningSeverityTag:
    """Parse NWS storm-based warning tags into one escalation record.

    Accepts an ``OfficialAlert``, a GeoJSON feature/properties dict, or raw
    warning text. Extracts TORNADO=OBSERVED/RADAR INDICATED/POSSIBLE,
    HAIL thresholds, WIND speeds, PDS, TORNADO EMERGENCY, FLASH FLOOD
    EMERGENCY and destructive damage-threat language. Missing tags stay empty
    or None; nothing is invented.
    """
    tag = WarningSeverityTag()
    params: dict[str, str] = {}
    event = ""
    text = ""
    if isinstance(source, OfficialAlert):
        event = source.event or ""
        text = " ".join([source.event or "", source.headline or "", source.description or "", source.instruction or ""])
        existing = getattr(source, "warning_tags", None)
        if isinstance(existing, WarningSeverityTag):
            return existing
        params = _parameters_dict({"parameters": getattr(source, "parameters", None)})
    elif isinstance(source, dict):
        props = source.get("properties") if isinstance(source.get("properties"), dict) else source
        event = str(props.get("event") or "")
        text = " ".join(str(props.get(k) or "") for k in ("event", "headline", "description", "instruction"))
        params = _parameters_dict(props)
    elif isinstance(source, str):
        text = source
    blob = " ".join(text.split())
    upper = blob.upper()
    param_blob = " ".join(f"{k.upper()}={v.upper()}" for k, v in params.items())

    # Tornado tag
    tor_raw = params.get("tornado", "").strip().upper()
    for token in ("OBSERVED", "RADAR INDICATED", "POSSIBLE"):
        if token in tor_raw or token in upper:
            if token == "OBSERVED" and "OBSERVED" in param_blob:
                tag.tornado = "OBSERVED"
                break
            if token in tor_raw:
                tag.tornado = token
                break
            if token == "RADAR INDICATED" and token in upper:
                tag.tornado = token
                break
            if token == "POSSIBLE" and "POSSIBLE" in upper:
                tag.tornado = token
                break
    if not tag.tornado and "TORNADO" in upper:
        if "RADAR INDICATED" in upper:
            tag.tornado = "RADAR INDICATED"
        elif "OBSERVED" in upper:
            tag.tornado = "OBSERVED"
        elif "POSSIBLE" in upper:
            tag.tornado = "POSSIBLE"

    # Hail threshold (inches)
    hail_raw = params.get("hail", "")
    if not hail_raw:
        m = re.search(r"HAIL[^\d]{0,20}(\d+(?:\.\d+)?)\s*(?:IN|INCH|\")", upper)
        if not m:
            m = re.search(r"(\d+(?:\.\d+)?)\s*(?:IN|INCHES?)\s+HAIL", upper)
        hail_raw = m.group(1) if m else ""
    if hail_raw:
        m = re.search(r"(\d+(?:\.\d+)?)", hail_raw)
        if m:
            try:
                tag.hail_inches = float(m.group(1))
            except ValueError:
                pass

    # Wind threshold (mph)
    wind_raw = params.get("wind", "")
    wind_knots = False
    if not wind_raw:
        m_knots = re.search(r"WIND[^\d]{0,20}(\d+)\s*(?:KTS?|KNOTS?)\b", upper)
        m = re.search(r"WIND[^\d]{0,20}(\d+)\s*MPH", upper)
        if not m:
            m = re.search(r"(\d+)\s*MPH\s+WIND", upper)
        if m:
            wind_raw = m.group(1)
        elif m_knots:
            wind_raw = m_knots.group(1)
            wind_knots = True
        else:
            wind_raw = ""
    if wind_raw:
        m = re.search(r"(\d+(?:\.\d+)?)", wind_raw)
        if m:
            try:
                value = float(m.group(1))
                if wind_knots or re.search(r"\b(?:KT|KTS|KNOTS?)\b", wind_raw.upper()):
                    value *= 1.15078
                tag.wind_mph = value
            except ValueError:
                pass

    damage = " ".join(v.upper() for k, v in params.items() if "damage" in k or "threat" in k)
    tag.pds = (
        "PARTICULARLY DANGEROUS" in upper or "PARTICULAR DANGEROUS" in upper
        or "PDS" in tor_raw or (params.get("pds", "").upper() in {"YES", "TRUE"})
        or ("CONSIDERABLE" in damage and "TORNADO" in upper)
    )
    tag.tornado_emergency = "TORNADO EMERGENCY" in upper
    tag.flash_flood_emergency = "FLASH FLOOD EMERGENCY" in upper
    tag.destructive = (
        "DESTRUCTIVE" in damage or "CATASTROPHIC" in damage
        or "DESTRUCTIVE" in upper and ("TORNADO" in upper or "THUNDERSTORM" in upper)
        or "CATASTROPHIC" in upper and "FLASH FLOOD" in upper
    )

    # Severity rank and compact label
    ev = (event or upper).lower()
    rank = 0
    parts: list[str] = []
    if "tornado warning" in ev or "tornado emergency" in ev:
        rank = 100
        if tag.tornado == "OBSERVED":
            rank += 30
            parts.append("TORNADO OBSERVED")
        elif tag.tornado == "RADAR INDICATED":
            rank += 20
            parts.append("TORNADO RADAR INDICATED")
        elif tag.tornado == "POSSIBLE":
            rank += 10
            parts.append("TORNADO POSSIBLE")
        if tag.tornado_emergency:
            rank += 50
            parts.append("TORNADO EMERGENCY")
    elif "flash flood warning" in ev or "flash flood emergency" in ev:
        rank = 80
        if tag.flash_flood_emergency:
            rank += 40
            parts.append("FLASH FLOOD EMERGENCY")
    elif "severe thunderstorm warning" in ev:
        rank = 60
    elif "warning" in ev or "emergency" in ev:
        rank = 55
    elif "watch" in ev:
        rank = 20
    elif "advisory" in ev or "statement" in ev:
        rank = 10
    if tag.pds:
        rank += 15
        parts.append("PDS")
    if tag.hail_inches is not None and tag.hail_inches > 0:
        if "severe thunderstorm" in ev or "tornado" in ev:
            rank += int(min(20, tag.hail_inches * 4))
        parts.append(f"HAIL {tag.hail_inches:.2f} IN")
    if tag.wind_mph is not None and tag.wind_mph > 0:
        if "severe thunderstorm" in ev or "tornado" in ev:
            rank += int(min(15, tag.wind_mph / 10))
        parts.append(f"WIND {tag.wind_mph:.0f} MPH")
    if tag.destructive:
        rank += 10
        parts.append("DESTRUCTIVE")
    tag.severity_rank = int(max(0, rank))
    tag.label = " · ".join(parts)
    return tag


def warning_tag_for(alert: OfficialAlert) -> WarningSeverityTag:
    """Return (and cache) the parsed warning tag for an alert."""
    existing = getattr(alert, "warning_tags", None)
    if isinstance(existing, WarningSeverityTag):
        return existing
    tag = parse_warning_tags(alert)
    try:
        alert.warning_tags = tag
    except Exception:
        pass
    return tag


def warning_escalation_color(alert_or_tag: OfficialAlert | WarningSeverityTag | None) -> str:
    """Map a warning escalation level to the Radar Room/UI colour."""
    tag = alert_or_tag if isinstance(alert_or_tag, WarningSeverityTag) else (
        warning_tag_for(alert_or_tag) if isinstance(alert_or_tag, OfficialAlert) else WarningSeverityTag()
    )
    if tag.tornado_emergency or tag.flash_flood_emergency:
        return "#ff1744"
    if tag.pds or "tornado warning" in (getattr(alert_or_tag, "event", "") or "").lower():
        return "#ff3b5c"
    if tag.hail_inches and tag.hail_inches >= 2.0 or (tag.wind_mph and tag.wind_mph >= 70):
        return "#ff8a3d"
    if tag.severity_rank >= 55:
        return "#ff8a3d"
    return "#ffd54a"


def parse_alert_feature(
    feature: dict[str, Any],
    now: datetime | None = None,
    *,
    force_lifecycle: str | None = None,
) -> OfficialAlert:
    props = _props(feature)
    ident, url = _alert_id_and_url(props.get("id", ""), props)
    alert = OfficialAlert(
        id=ident,
        event=str(props.get("event") or "Weather alert"),
        status=str(props.get("status") or "Actual"),
        message_type=str(props.get("messageType") or "Alert"),
        severity=str(props.get("severity") or "Unknown"),
        certainty=str(props.get("certainty") or "Unknown"),
        urgency=str(props.get("urgency") or "Unknown"),
        headline=str(props.get("headline") or ""),
        description=str(props.get("description") or ""),
        instruction=str(props.get("instruction") or ""),
        sender_name=str(props.get("senderName") or ""),
        area_desc=str(props.get("areaDesc") or ""),
        issued=parse_time(props.get("sent") or props.get("effective")),
        effective=parse_time(props.get("effective") or props.get("onset")),
        onset=parse_time(props.get("onset")),
        expires=parse_time(props.get("expires")),
        ends=parse_time(props.get("ends")),
        references=_normalise_references(props.get("references")),
        geometry=_feature_geometry(feature),
        source_id=ident,
        url=url,
        lifecycle="active",
    )
    if force_lifecycle:
        alert.lifecycle = force_lifecycle
    else:
        alert.lifecycle = classify_lifecycle(alert, now=now)
    try:
        props_dict = _props(feature)
        params = _parameters_dict(props_dict)
        tag = parse_warning_tags({
            "event": alert.event, "headline": alert.headline,
            "description": alert.description, "instruction": alert.instruction,
            "parameters": params,
        })
        alert.warning_tags = tag
        alert.parameters = params
    except Exception:
        pass
    return alert


def parse_alert_features(
    features: Iterable[dict[str, Any]],
    now: datetime | None = None,
    *,
    force_lifecycle: str | None = None,
) -> list[OfficialAlert]:
    out: list[OfficialAlert] = []
    for feature in features or []:
        if isinstance(feature, dict):
            out.append(parse_alert_feature(feature, now=now, force_lifecycle=force_lifecycle))
    return out


def build_alert_feed(
    features: Iterable[dict[str, Any]] | None,
    fetched_at: datetime | None = None,
    now: datetime | None = None,
    *,
    mode: str = "live",
    url: str = "",
    cached: bool = False,
    coverage: str = "",
    attribution: str = NWS_ALERT_ATTRIBUTION,
    error: str | None = None,
) -> AlertFeed:
    """Build an AlertFeed from active-endpoint GeoJSON features.

    ``mode`` is one of live, cached, sample, replay. Pass ``error`` to create an
    explicit unavailable feed; that state is never converted to ``none``.
    """
    now_utc = to_utc(now or utcnow())
    fetched = to_utc(fetched_at or now_utc)
    effective_mode = "replay" if mode == "replay" else ("sample" if mode == "sample" else ("cached" if cached or mode == "cached" else "live"))
    provenance = DataProvenance(
        source_id="nws-active-alerts",
        source="NOAA National Weather Service official alerts",
        product="NWS active alerts (api.weather.gov/alerts/active)",
        coverage=coverage or "Selected point",
        units="text",
        valid_time=fetched,
        fetch_time=fetched,
        mode=effective_mode,
        url=url or NWS_ALERTS_URL,
        attribution=attribution,
        notes="Official alerts are passed through without AI modification.",
    )
    if error is not None:
        return AlertFeed(
            state="unavailable",
            alerts=[],
            fetched_at=fetched,
            valid_at=fetched,
            detail=(
                f"Alert feed unavailable: {error}. This is not an all-clear; "
                "MIST cannot confirm whether alerts are in effect. Check weather.gov directly."
            ),
            url=url or NWS_ALERTS_URL,
            provenance=provenance,
        )

    if mode == "replay":
        alerts = parse_alert_features(features or [], now=now_utc, force_lifecycle="historical_replay")
        return AlertFeed(
            state="replay",
            alerts=alerts,
            fetched_at=fetched,
            valid_at=fetched,
            detail=(
                "Historical replay: archived alerts are historical records only. "
                "They are not current warnings and are never counted as active."
            ),
            url=url,
            provenance=provenance,
        )

    if mode == "sample":
        alerts = parse_alert_features(features or [], now=now_utc)
        return AlertFeed(
            state="sample",
            alerts=alerts,
            fetched_at=fetched,
            valid_at=fetched,
            detail="Sample fixture alerts for layout only. They are not official current warnings.",
            url=url,
            provenance=provenance,
        )

    alerts = parse_alert_features(features or [], now=now_utc)
    current = [a for a in alerts if a.lifecycle in {"active", "updated"}]
    counts: dict[str, int] = {}
    for a in alerts:
        counts[a.lifecycle] = counts.get(a.lifecycle, 0) + 1
    ignored = [f"{counts[k]} {k}" for k in ("expired", "cancelled") if counts.get(k)]
    as_of = format_utc(fetched, "%Y-%m-%d %H:%M UTC")
    prefix = ""
    if cached or effective_mode == "cached":
        prefix = f"Cached alert feed (stale, {format_age(fetched, now_utc)}). "
    if current:
        state = "active"
        detail = prefix + f"{len(current)} active official alert(s) returned for this location as of {as_of}."
        if ignored:
            detail += " Also received and filtered from current alerts: " + ", ".join(ignored) + "."
    else:
        state = "none"
        detail = prefix + f"No active alerts returned for this location as of {as_of}."
        if ignored:
            detail += " Filtered from the returned feed: " + ", ".join(ignored) + "."
    return AlertFeed(
        state=state,
        alerts=alerts,
        fetched_at=fetched,
        valid_at=fetched,
        detail=detail,
        url=url,
        provenance=provenance,
    )


def unavailable_alert_feed(
    error: str,
    *,
    fetched_at: datetime | None = None,
    url: str = "",
    coverage: str = "",
) -> AlertFeed:
    return build_alert_feed(
        None, fetched_at=fetched_at, now=fetched_at, url=url, coverage=coverage, error=error or "no response"
    )


def alert_feed_is_current(feed: AlertFeed | None) -> bool:
    """True only for a successful live/sample feed with at least one current alert."""
    if feed is None:
        return False
    return feed.state in {"active"} and bool(feed.current_alerts())


def alert_summary_line(feed: AlertFeed | None) -> str:
    if feed is None:
        return "Alert feed not loaded. This is not an all-clear."
    return feed.detail or alert_summary_fallback(feed)


def alert_summary_fallback(feed: AlertFeed) -> str:
    if feed.state == "unavailable":
        return "Alert feed unavailable. This is not an all-clear."
    if feed.state == "none":
        return feed.detail
    if feed.state == "replay":
        return "Historical replay — archived alerts are not current."
    if feed.state == "sample":
        return "Sample alert state — not a live alert check."
    return f"{len(feed.current_alerts())} active official alert(s)."


# ---------------------------------------------------------------------------
# Change tracking and notification policy (added for the daily-driver shell)
# ---------------------------------------------------------------------------
def alert_category(alert_or_event: OfficialAlert | str | None) -> str:
    """Classify an alert for notification policy and map colours.

    Returns one of ``warning``, ``watch``, ``advisory`` or ``other``.
    """
    event = alert_or_event.event if isinstance(alert_or_event, OfficialAlert) else str(alert_or_event or "")
    text = event.lower()
    if "warning" in text or "emergency" in text:
        return "warning"
    if "watch" in text:
        return "watch"
    if "advisory" in text or "statement" in text:
        return "advisory"
    return "other"


# Kept separate from alert_category so an upgrade can be detected even when
# the event wording changes (for example "Severe Thunderstorm Watch" becomes
# "Severe Thunderstorm Warning").
def alert_event_rank(alert_or_event: OfficialAlert | str | None) -> int:
    category = alert_category(alert_or_event)
    return {"warning": 3, "watch": 2, "advisory": 1, "other": 0}.get(category, 0)


severity_rank = alert_event_rank


def _current_alerts(value: AlertFeed | Iterable[OfficialAlert] | None) -> list[OfficialAlert]:
    if value is None:
        return []
    if isinstance(value, AlertFeed):
        return [a for a in value.current_alerts()]
    return [a for a in value if getattr(a, "lifecycle", "active") in {"active", "updated"}]


def _all_alerts(value: AlertFeed | Iterable[OfficialAlert] | None) -> list[OfficialAlert]:
    if value is None:
        return []
    if isinstance(value, AlertFeed):
        return list(value.alerts)
    return list(value)


def _reference_ids(alert: OfficialAlert) -> set[str]:
    out: set[str] = set()
    for ref in alert.references or []:
        if isinstance(ref, dict):
            for key in ("identifier", "id", "@id"):
                val = ref.get(key)
                if val:
                    out.add(str(val).rstrip("/").rsplit("/", 1)[-1])
        elif isinstance(ref, str) and ref.strip():
            out.add(ref.strip().rstrip("/").rsplit("/", 1)[-1])
    return out


def _is_cancel(alert: OfficialAlert) -> bool:
    return alert.lifecycle == "cancelled" or alert.message_type.strip().lower() == "cancel"


def _changed(previous: OfficialAlert, current: OfficialAlert) -> bool:
    return (
        previous.event != current.event
        or previous.headline != current.headline
        or previous.description != current.description
        or previous.instruction != current.instruction
        or previous.severity != current.severity
        or previous.expires != current.expires
        or previous.ends != current.ends
        or previous.message_type != current.message_type
    )


def diff_alert_lifecycles(
    previous: AlertFeed | Iterable[OfficialAlert] | None,
    current: AlertFeed | Iterable[OfficialAlert] | None,
    *,
    now: datetime | None = None,
) -> list[tuple[OfficialAlert, str]]:
    """Compare two alert snapshots and return ``(alert, kind)`` changes.

    Kinds are ``new``, ``updated``, ``upgraded`` and ``cancelled``.  Callers
    must only pass current/live feeds; replay, sample and unavailable feeds
    never produce notifications.  Removed alerts are reported as cancelled
    only when the current value is a real feed (not ``None``).
    """
    if current is None:
        return []
    if isinstance(current, AlertFeed):
        if current.state in {"unavailable", "replay", "sample"}:
            return []
        current_all = list(current.alerts)
        current_live = current.current_alerts()
        now_utc = to_utc(now or utcnow())
        current_live = [
            a for a in current_live
            if not ((a.expires or a.ends) is not None and to_utc(a.expires or a.ends) <= now_utc)
        ]
    else:
        current_all = list(current)
        now_utc = to_utc(now or utcnow())
        current_live = [
            a for a in current_all
            if getattr(a, "lifecycle", "active") in {"active", "updated"}
            and not _is_cancel(a)
            and not ((a.expires or a.ends) is not None and to_utc(a.expires or a.ends) <= now_utc)
        ]
    prev_all = _all_alerts(previous)
    prev_live = _current_alerts(previous)
    prev_by_id = {a.id: a for a in prev_all}
    prev_by_ref: dict[str, list[OfficialAlert]] = {}
    for a in prev_live:
        for rid in _reference_ids(a):
            prev_by_ref.setdefault(rid, []).append(a)

    changes: list[tuple[OfficialAlert, str]] = []
    seen_ids: set[str] = set()

    def match_previous(alert: OfficialAlert) -> OfficialAlert | None:
        if alert.id in prev_by_id:
            return prev_by_id[alert.id]
        for rid in _reference_ids(alert):
            if rid in prev_by_id:
                return prev_by_id[rid]
            if rid in prev_by_ref:
                return prev_by_ref[rid][0]
        # Fall back to event + area for feeds that re-key an update.
        for old in prev_live:
            if old.event == alert.event and old.area_desc == alert.area_desc:
                return old
        return None

    # Explicit cancellations first (current feed still lists the cancelled record).
    for alert in current_all:
        if not _is_cancel(alert):
            continue
        old = match_previous(alert)
        if old is not None:
            seen_ids.add(old.id)
            changes.append((alert, "cancelled"))

    # Current active/updated alerts.
    for alert in current_live:
        seen_ids.add(alert.id)
        old = match_previous(alert)
        if old is None:
            changes.append((alert, "new"))
            continue
        rank_old = alert_event_rank(old)
        rank_new = alert_event_rank(alert)
        severity_words = {"unknown": 0, "minor": 1, "moderate": 2, "severe": 3, "extreme": 4}
        sev_old = severity_words.get((old.severity or "").strip().lower(), 0)
        sev_new = severity_words.get((alert.severity or "").strip().lower(), 0)
        is_update = (
            alert.message_type.strip().lower() == "update"
            or bool(alert.references)
            or old.id == alert.id
        )
        tag_old = warning_tag_for(old)
        tag_new = warning_tag_for(alert)
        tag_upgrade = (
            tag_new.severity_rank > tag_old.severity_rank
            and tag_new.severity_rank > 0
            and (tag_new.tornado_emergency != tag_old.tornado_emergency
                 or tag_new.pds != tag_old.pds
                 or (tag_new.hail_inches or 0) > (tag_old.hail_inches or 0)
                 or (tag_new.wind_mph or 0) > (tag_old.wind_mph or 0)
                 or tag_new.destructive != tag_old.destructive
                 or (tag_new.tornado or "") != (tag_old.tornado or ""))
        )
        if rank_new > rank_old or (rank_new == rank_old and sev_new > sev_old) or tag_upgrade:
            changes.append((alert, "upgraded"))
        elif is_update and _changed(old, alert):
            changes.append((alert, "updated"))
        elif alert.message_type.strip().lower() == "update" and old.id != alert.id:
            changes.append((alert, "updated"))

    # An alert that disappeared from a successful live feed is effectively cancelled,
    # unless a current alert references it (that is an update/replacement).
    live_ids = {a.id for a in current_live}
    referenced_old_ids: set[str] = set()
    for alert in current_live:
        referenced_old_ids |= _reference_ids(alert)
    for old in prev_live:
        if old.id in seen_ids or old.id in live_ids or old.id in referenced_old_ids:
            continue
        # Suppress removal when the current feed still contains a cancelled version.
        if any(_is_cancel(a) and (a.id == old.id or old.id in _reference_ids(a)) for a in current_all):
            continue
        changes.append((old, "cancelled"))
    return changes


def should_notify(alert: OfficialAlert, kind: str, config=None) -> bool:
    """Decide whether an alert lifecycle change deserves a desktop notification.

    Only newly issued or upgraded Watches and Warnings notify by default.
    Advisories are opt-in via ``notify_advisories``.  Updates and cancellations
    do not raise a notification.
    """
    if kind not in {"new", "upgraded"}:
        return False
    category = alert_category(alert)
    if category == "warning":
        return bool(getattr(config, "notify_warning", True)) if config is not None else True
    if category == "watch":
        return bool(getattr(config, "notify_watch", True)) if config is not None else True
    if category == "advisory":
        return bool(getattr(config, "notify_advisories", False)) if config is not None else False
    return False


__all__ = [
    "NWS_ALERTS_URL",
    "alert_category",
    "alert_event_rank",
    "alert_feed_is_current",
    "alert_summary_fallback",
    "alert_summary_line",
    "build_alert_feed",
    "classify_lifecycle",
    "diff_alert_lifecycles",
    "parse_alert_feature",
    "parse_alert_features",
    "parse_warning_tags",
    "severity_rank",
    "should_notify",
    "unavailable_alert_feed",
    "warning_escalation_color",
    "warning_tag_for",
]
