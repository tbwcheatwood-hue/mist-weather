#!/usr/bin/env python3
"""Keyless live check of the NWS active-alerts polygon path used by Radar Room.

Fetches https://api.weather.gov/alerts/active, parses the features through
MIST's own alert-normalization code (mist_weather.analysis.alerts), and reports:

  * counts by state/area and event
  * polygon geometry vs point/other geometry vs no geometry
  * shape validation (finite numbers, lon/lat ranges, ring length, closure)
  * whether MIST classifies each alert as current (active/updated)

It never fabricates data. If the feed has zero active alerts it says so. It
exits non-zero only when the feed cannot be fetched/parsed or a feature fails
MIST alert parsing. Geometry problems are reported as warnings with counts.

Usage:
    .venv/bin/python tools/verify_alerts.py [--limit N] [--timeout SECONDS]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

from mist_weather.analysis.alerts import NWS_ALERTS_URL, build_alert_feed, parse_alert_features  # noqa: E402

USER_AGENT = "MIST-weather/0.2 (Linux desktop weather workstation; alert verification)"


def _validate_ring(ring: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(ring, list):
        return ["ring is not a list"]
    if len(ring) < 4:
        errors.append(f"ring has {len(ring)} positions (need at least 4)")
    for idx, pos in enumerate(ring):
        if not isinstance(pos, (list, tuple)) or len(pos) < 2:
            errors.append(f"position {idx} is not [lon, lat]")
            continue
        try:
            lon, lat = float(pos[0]), float(pos[1])
        except (TypeError, ValueError):
            errors.append(f"position {idx} has non-numeric coordinates")
            continue
        if not (math.isfinite(lon) and math.isfinite(lat)):
            errors.append(f"position {idx} is not finite")
        elif not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            errors.append(f"position {idx} out of range: lon={lon}, lat={lat}")
    if len(ring) >= 3:
        try:
            first = (float(ring[0][0]), float(ring[0][1]))
            last = (float(ring[-1][0]), float(ring[-1][1]))
            if first != last:
                errors.append("ring is not closed (first position != last position)")
        except (TypeError, ValueError, IndexError):
            pass
    return errors


def _validate_geometry(geometry: object) -> tuple[str, list[str]]:
    """Return (kind, errors): kind is polygon | point | other | none."""
    if not isinstance(geometry, dict):
        return "none", []
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if gtype == "Polygon":
        polygons = [coords]
    elif gtype == "MultiPolygon":
        polygons = coords
    elif gtype == "Point":
        errs = []
        if not isinstance(coords, list) or len(coords) < 2:
            errs.append("point coordinates malformed")
        return "point", errs
    else:
        return "other", [f"unsupported geometry type {gtype!r}"]
    errors: list[str] = []
    if not isinstance(polygons, list) or not polygons:
        return "polygon", ["polygon geometry has no polygons"]
    ring_count = 0
    for p_idx, poly in enumerate(polygons):
        if not isinstance(poly, list) or not poly:
            errors.append(f"polygon {p_idx} has no rings")
            continue
        for r_idx, ring in enumerate(poly):
            ring_count += 1
            for err in _validate_ring(ring):
                errors.append(f"polygon {p_idx} ring {r_idx}: {err}")
    if ring_count == 0:
        errors.append("polygon geometry has no rings")
    return "polygon", errors


_US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV",
    "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN",
    "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC", "PR", "VI", "GU", "AS", "MP",
}


def _area_state(area_desc: str) -> str:
    """First US state/territory code found in areaDesc, else 'unknown'.

    Never guessed from geometry: an alert with no US state code in its area
    text (for example marine zones) is reported as 'unknown'.
    """
    if not area_desc:
        return "unknown"
    for match in re.finditer(r"(?:,\s*|\s)([A-Z]{2})(?![A-Za-z])", area_desc):
        code = match.group(1)
        if code in _US_STATES:
            return code
    if area_desc.strip() in _US_STATES:
        return area_desc.strip()
    return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify MIST's live NWS alert polygon path (read-only).")
    parser.add_argument("--limit", type=int, default=0, help="inspect only the first N features (default 0 = all returned)")
    parser.add_argument("--timeout", type=float, default=20.0, help="HTTP timeout in seconds")
    args = parser.parse_args(argv)

    # The nationwide active endpoint returns the full current set in one JSON
    # document. NWS rejects unknown/unsupported query parameters with HTTP 400,
    # so this tool sends none (``--limit`` caps how many features are inspected).
    url = NWS_ALERTS_URL
    print(f"Fetching NWS active alerts: {url}")
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json, application/json"},
            timeout=args.timeout,
        )
    except Exception as exc:  # noqa: BLE001 - report the network failure clearly
        print(f"FEED UNREACHABLE: {type(exc).__name__}: {exc}")
        return 2
    print(f"HTTP {resp.status_code} · {len(resp.content)} bytes")
    if resp.status_code != 200:
        print(f"FEED ERROR: HTTP {resp.status_code} from NWS")
        return 2
    try:
        payload = resp.json()
    except ValueError as exc:
        print(f"FEED ERROR: invalid JSON: {exc}")
        return 2
    features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, list):
        print("FEED ERROR: response has no features list")
        return 2
    total_features = len(features)
    if args.limit and args.limit > 0:
        features = features[: args.limit]
    now = datetime.now(timezone.utc)
    print(f"Features returned by NWS: {total_features}" + (
        f" · inspecting first {len(features)} (--limit)" if len(features) != total_features else ""))

    try:
        alerts = parse_alert_features(features, now=now)
        feed = build_alert_feed(
            features, fetched_at=now, now=now, mode="live",
            url=url, coverage="CONUS / nationwide active feed",
        )
    except Exception as exc:  # noqa: BLE001 - a MIST parsing failure is a real failure
        print(f"MIST ALERT PARSING FAILED: {type(exc).__name__}: {exc}")
        return 1

    current = feed.current_alerts()
    print(f"MIST alert feed state: {feed.state} · current alerts: {len(current)} of {len(alerts)} parsed")
    print(f"MIST feed detail: {feed.detail}")
    if not alerts:
        print("RESULT: NWS returned zero active alerts right now. Nothing to draw; the polygon path was not exercised by live data.")
        print("MIST will show 'No active alerts returned' (not an unavailable feed, and not an all-clear).")
        return 0

    kinds: Counter[str] = Counter()
    geom_errors: Counter[str] = Counter()
    events: Counter[str] = Counter()
    states: Counter[str] = Counter()
    lifecycle: Counter[str] = Counter()
    alert_parse_failures = 0
    for idx, (feature, alert) in enumerate(zip(features, alerts)):
        kind, errors = _validate_geometry(getattr(alert, "geometry", None))
        kinds[kind] += 1
        for err in errors:
            geom_errors[err] += 1
        if errors:
            print(f"  geometry warning [{alert.event} · {alert.id}]: {'; '.join(errors)}")
        events[alert.event or "Weather alert"] += 1
        states[_area_state(alert.area_desc)] += 1
        lifecycle[alert.lifecycle] += 1
        try:
            json.dumps(alert.geometry)
        except (TypeError, ValueError) as exc:
            alert_parse_failures += 1
            print(f"  geometry not JSON-serializable [{alert.id}]: {exc}")

    print("\nBy lifecycle (MIST classification):", dict(sorted(lifecycle.items())))
    print("By geometry kind:")
    for kind in ("polygon", "point", "other", "none"):
        print(f"  {kind:8s}: {kinds.get(kind, 0)}")
    print("By state (from areaDesc; 'unknown' when areaDesc has no state):")
    for state, count in states.most_common(15):
        print(f"  {state}: {count}")
    print("By event (top 15):")
    for event, count in events.most_common(15):
        print(f"  {event}: {count}")
    print(f"Geometry shape warnings: {sum(geom_errors.values())} across {kinds.get('polygon', 0)} polygon alerts")
    for err, count in geom_errors.most_common(10):
        print(f"  {count}× {err}")
    if alert_parse_failures:
        print(f"ALERT GEOMETRY PARSE FAILURES: {alert_parse_failures}")
        return 1
    if kinds.get("polygon", 0) == 0:
        print("RESULT: Parser ran, but no active alert has polygon geometry right now. Polygon drawing was not exercised by live data.")
        return 0
    print("RESULT: OK — live NWS alerts parsed through MIST normalization; polygon geometry validated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
