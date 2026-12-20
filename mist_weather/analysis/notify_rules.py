"""Smart alert notification rules: category, lifecycle and optional radius (no Qt)."""
from __future__ import annotations

from typing import Any

from ..util import haversine_km

_KM_PER_MILE = 1.609344


def _coords_from_geometry(geometry: Any) -> list[tuple[float, float]]:
    if not isinstance(geometry, dict):
        return []
    gtype = str(geometry.get("type") or "")
    coords = geometry.get("coordinates")
    out: list[tuple[float, float]] = []

    def add_point(pt: Any) -> None:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                lon, lat = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                return
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                out.append((lat, lon))

    def walk(node: Any) -> None:
        if not isinstance(node, (list, tuple)) or not node:
            return
        if isinstance(node[0], (int, float)) and len(node) >= 2:
            add_point(node)
            return
        for child in node:
            walk(child)

    if gtype == "GeometryCollection":
        for geom in geometry.get("geometries") or []:
            out.extend(_coords_from_geometry(geom))
    else:
        walk(coords)
    return out


def alert_distance_miles(alert: Any, lat: float | None, lon: float | None) -> float | None:
    """Distance in miles from a point to the nearest vertex of alert geometry."""
    if lat is None or lon is None:
        return None
    geometry = alert.get("geometry") if isinstance(alert, dict) else getattr(alert, "geometry", None)
    points = _coords_from_geometry(geometry)
    if not points:
        return None
    try:
        plat, plon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    nearest_km = min(haversine_km(plat, plon, alat, alon) for alat, alon in points)
    return nearest_km / _KM_PER_MILE


def _event_category(event: str) -> str:
    text = str(event or "").lower()
    if "warning" in text:
        return "warning"
    if "watch" in text:
        return "watch"
    if "advisory" in text or "statement" in text:
        return "advisory"
    return "other"


def should_notify(alert: Any, change_kind: str, *, watch: bool = True, warning: bool = True,
                  advisories: bool = False, radius_miles: float | None = None,
                  place_lat: float | None = None, place_lon: float | None = None,
                  **_unused: Any) -> tuple[bool, str]:
    """Decide whether an alert change should raise a desktop notification.

    Returns ``(notify, reason)``. Cancelled/expired updates never notify.
    """
    kind = str(change_kind or "new").strip().lower()
    if kind in {"cancelled", "canceled", "cancel"}:
        return False, "cancelled alerts do not notify"
    if kind not in {"new", "upgraded", "upgrade", "updated"}:
        return False, f"ignored change: {kind or 'unknown'}"
    event = str(alert.get("event") if isinstance(alert, dict) else getattr(alert, "event", "") or "")
    category = _event_category(event)
    if category == "warning":
        if not warning:
            return False, "warnings disabled"
    elif category == "watch":
        if not watch:
            return False, "watches disabled"
    elif category == "advisory":
        if not advisories:
            return False, "advisories disabled"
    else:
        if not advisories:
            return False, "notification category disabled"
    if radius_miles is not None:
        try:
            limit = float(radius_miles)
        except (TypeError, ValueError):
            limit = 0.0
        if limit > 0 and place_lat is not None and place_lon is not None:
            dist = alert_distance_miles(alert, place_lat, place_lon)
            if dist is not None and dist > limit:
                return False, f"outside {limit:g} mile radius ({dist:.0f} mi away)"
    return True, "notify"


__all__ = ["alert_distance_miles", "should_notify"]
