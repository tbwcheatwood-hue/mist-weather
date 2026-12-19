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

from ..contracts import AlertFeed, DataProvenance, OfficialAlert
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
    if isinstance(geom, dict) and geom.get("type") and geom.get("coordinates") is not None:
        # An empty coordinate list carries no usable polygon; keep it as None.
        coords = geom.get("coordinates")
        if isinstance(coords, list) and len(coords) == 0:
            return None
        return geom
    return None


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


__all__ = [
    "NWS_ALERTS_URL",
    "alert_feed_is_current",
    "alert_summary_fallback",
    "alert_summary_line",
    "build_alert_feed",
    "classify_lifecycle",
    "parse_alert_feature",
    "parse_alert_features",
    "unavailable_alert_feed",
]
