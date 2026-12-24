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


# ---------------------------------------------------------------------------
# Severe-overlay geometry: polygons, MDs, lightning jumps and cell ETA cones
# ---------------------------------------------------------------------------
import math
from datetime import datetime, timezone

from ..contracts import LightningStrike, SpcMesoDiscussion, StormCellTrack, WatchImpact

_KM_PER_DEG_LAT = 110.57
_KM_PER_DEG_LON = 111.32
_KT_TO_KMH = 1.852


def _raw_geometry(alert: Any) -> dict | None:
    geometry = alert.get("geometry") if isinstance(alert, dict) else getattr(alert, "geometry", None)
    if isinstance(geometry, str):
        try:
            import json
            geometry = json.loads(geometry)
        except (TypeError, ValueError):
            return None
    if isinstance(geometry, dict) and "geometry" in geometry and "type" not in geometry:
        return _raw_geometry(geometry)
    return geometry if isinstance(geometry, dict) else None


def alert_polygon_rings(alert: Any) -> list[list[tuple[float, float]]]:
    """Return all polygon rings of an alert/MD/watch as (lat, lon) lists."""
    geometry = _raw_geometry(alert)
    if geometry is None and not isinstance(alert, dict):
        geometry = _raw_geometry(getattr(alert, "geometry", None))
    if not geometry:
        return []
    gtype = str(geometry.get("type") or "")
    coords = geometry.get("coordinates")
    raw_polys: list = []
    if gtype == "Polygon":
        raw_polys = [coords]
    elif gtype == "MultiPolygon":
        raw_polys = coords if isinstance(coords, list) else []
    elif gtype == "GeometryCollection":
        rings: list[list[tuple[float, float]]] = []
        for geom in geometry.get("geometries") or []:
            rings.extend(alert_polygon_rings({"geometry": geom}))
        return rings
    else:
        return []
    out: list[list[tuple[float, float]]] = []
    for poly in raw_polys:
        if not isinstance(poly, list):
            continue
        for ring in poly:
            if not isinstance(ring, list) or len(ring) < 3:
                continue
            pts: list[tuple[float, float]] = []
            try:
                for pos in ring:
                    lon, lat = float(pos[0]), float(pos[1])
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        pts.append((lat, lon))
            except (TypeError, ValueError, IndexError):
                continue
            if len(pts) >= 3:
                out.append(pts)
    return out


def _ring_bbox(ring: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    lats = [p[0] for p in ring]
    lons = [p[1] for p in ring]
    return min(lats), min(lons), max(lats), max(lons)


def point_in_ring(lat: float, lon: float, ring: list[tuple[float, float]]) -> bool:
    """Even-odd ray casting point-in-polygon test for one (lat, lon) ring."""
    inside = False
    pts = list(ring or [])
    if len(pts) < 3:
        return False
    j = len(pts) - 1
    for i in range(len(pts)):
        yi, xi = pts[i][0], pts[i][1]
        yj, xj = pts[j][0], pts[j][1]
        if (yi > lat) != (yj > lat):
            x_int = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < x_int:
                inside = not inside
        j = i
    return inside


def point_in_rings(lat: float, lon: float, rings: list[list[tuple[float, float]]]) -> bool:
    return any(point_in_ring(lat, lon, ring) for ring in rings or [])


def _ring_list(raw: Any) -> list[list[tuple[float, float]]]:
    rings: list[list[tuple[float, float]]] = []
    if not isinstance(raw, list):
        return rings
    for ring in raw:
        if not isinstance(ring, list) or len(ring) < 3:
            continue
        pts: list[tuple[float, float]] = []
        for pos in ring:
            try:
                pts.append((float(pos[1]), float(pos[0])))
            except (TypeError, ValueError, IndexError):
                continue
        if len(pts) >= 3:
            rings.append(pts)
    return rings


def alert_polygon_groups(alert: Any) -> list[list[list[tuple[float, float]]]]:
    """Return polygons as ``[outer_ring, hole_ring, ...]`` groups.

    Holes stay attached to their outer ring so containment tests do not treat
    a point inside a hole as inside the alert.
    """
    geometry = _raw_geometry(alert)
    if not isinstance(geometry, dict):
        return []
    gtype = str(geometry.get("type") or "")
    coords = geometry.get("coordinates")
    groups: list[list[list[tuple[float, float]]]] = []
    if gtype == "Polygon":
        rings = _ring_list(coords)
        if rings:
            groups.append(rings)
    elif gtype == "MultiPolygon" and isinstance(coords, list):
        for poly in coords:
            rings = _ring_list(poly)
            if rings:
                groups.append(rings)
    elif gtype == "GeometryCollection":
        for geom in geometry.get("geometries") or []:
            groups.extend(alert_polygon_groups({"geometry": geom}))
    return groups


def _point_in_groups(lat: float, lon: float, groups: list[list[list[tuple[float, float]]]]) -> bool:
    for rings in groups:
        if not rings:
            continue
        if point_in_ring(lat, lon, rings[0]) and not any(point_in_ring(lat, lon, hole) for hole in rings[1:]):
            return True
    return False


def alert_contains_point(alert: Any, lat: float, lon: float) -> bool:
    groups = alert_polygon_groups(alert)
    if groups:
        return _point_in_groups(lat, lon, groups)
    return point_in_rings(lat, lon, alert_polygon_rings(alert))


def _segments_intersect(a: tuple[float, float], b: tuple[float, float],
                        c: tuple[float, float], d: tuple[float, float]) -> bool:
    def orient(p, q, r):
        return (q[1] - p[1]) * (r[0] - p[0]) - (q[0] - p[0]) * (r[1] - p[1])

    def on_segment(p, q, r):
        return (min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12
                and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12)

    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) < 1e-12 and on_segment(a, c, b):
        return True
    if abs(o2) < 1e-12 and on_segment(a, d, b):
        return True
    if abs(o3) < 1e-12 and on_segment(c, a, d):
        return True
    if abs(o4) < 1e-12 and on_segment(c, b, d):
        return True
    return False


def rings_intersect(rings_a: list[list[tuple[float, float]]],
                    rings_b: list[list[tuple[float, float]]]) -> bool:
    """True when any two polygon rings overlap, intersect or contain each other."""
    if not rings_a or not rings_b:
        return False
    for ra in rings_a:
        ba = _ring_bbox(ra)
        for rb in rings_b:
            bb = _ring_bbox(rb)
            if ba[2] < bb[0] or bb[2] < ba[0] or ba[3] < bb[1] or bb[3] < ba[1]:
                continue
            if point_in_ring(ra[0][0], ra[0][1], rb) or point_in_ring(rb[0][0], rb[0][1], ra):
                return True
            n, m = len(ra), len(rb)
            for i in range(n):
                a1, a2 = ra[i], ra[(i + 1) % n]
                for j in range(m):
                    if _segments_intersect(a1, a2, rb[j], rb[(j + 1) % m]):
                        return True
    return False


def alert_intersects_polygons(alert: Any, other_rings: list[list[tuple[float, float]]]) -> bool:
    return rings_intersect(alert_polygon_rings(alert), other_rings)


def alert_intersects_alert(alert_a: Any, alert_b: Any) -> bool:
    return rings_intersect(alert_polygon_rings(alert_a), alert_polygon_rings(alert_b))


def md_rings(md: SpcMesoDiscussion | dict[str, Any]) -> list[list[tuple[float, float]]]:
    if isinstance(md, dict):
        rings = md.get("rings") or []
    else:
        rings = getattr(md, "rings", []) or []
    out: list[list[tuple[float, float]]] = []
    for ring in rings or []:
        pts: list[tuple[float, float]] = []
        for pos in ring or []:
            try:
                pts.append((float(pos[0]), float(pos[1])))
            except (TypeError, ValueError, IndexError):
                continue
        if len(pts) >= 3:
            out.append(pts)
    return out


def normalize_points(points: Any) -> list[dict[str, Any]]:
    """Normalize saved-location-like objects/dicts to plain point dicts."""
    out: list[dict[str, Any]] = []
    for item in points or []:
        if isinstance(item, dict):
            lat, lon = item.get("lat"), item.get("lon")
            ident = item.get("id") or item.get("location_id") or ""
            name = item.get("name") or item.get("location_name") or ident
        else:
            lat, lon = getattr(item, "lat", None), getattr(item, "lon", None)
            ident = getattr(item, "id", "") or ""
            name = getattr(item, "label", None) or getattr(item, "name", None) or ident
        if lat is None or lon is None:
            continue
        if getattr(item, "is_sample", False) or (isinstance(item, dict) and item.get("is_sample")):
            continue
        try:
            out.append({"id": str(ident), "name": str(name), "lat": float(lat), "lon": float(lon)})
        except (TypeError, ValueError):
            continue
    return out


def points_inside_alert(alert: Any, points: Any) -> list[dict[str, Any]]:
    groups = alert_polygon_groups(alert)
    rings = alert_polygon_rings(alert)
    hits: list[dict[str, Any]] = []
    for pt in normalize_points(points):
        inside = _point_in_groups(pt["lat"], pt["lon"], groups) if groups else (bool(rings) and point_in_rings(pt["lat"], pt["lon"], rings))
        if inside:
            hits.append(pt)
    return hits


def alert_intersects_points(alert: Any, points: Any) -> list[dict[str, Any]]:
    """Points contained by the alert polygon, or whose watch radius touches it."""
    rings = alert_polygon_rings(alert)
    groups = alert_polygon_groups(alert)
    normalized = normalize_points(points)
    if not rings:
        return []
    hits: list[dict[str, Any]] = []
    for pt in normalized:
        inside = _point_in_groups(pt["lat"], pt["lon"], groups) if groups else point_in_rings(pt["lat"], pt["lon"], rings)
        if inside:
            hits.append(pt)
            continue
        # Also check a small ring around the pin so nearby polygons count.
        dist = alert_distance_miles(alert, pt["lat"], pt["lon"])
        if dist is not None and dist <= 2.0:
            hits.append(pt)
    return hits


def points_near_rings(rings: list[list[tuple[float, float]]], points: Any, margin_deg: float = 0.25) -> list[dict[str, Any]]:
    normalized = normalize_points(points)
    if not rings:
        return []
    boxes = [_ring_bbox(r) for r in rings]
    hits: list[dict[str, Any]] = []
    for pt in normalized:
        lat, lon = pt["lat"], pt["lon"]
        if any(point_in_ring(lat, lon, ring) for ring in rings):
            hits.append(pt)
            continue
        if any((b[0] - margin_deg <= lat <= b[2] + margin_deg and b[1] - margin_deg <= lon <= b[3] + margin_deg) for b in boxes):
            # Bounding box is coarse; verify nearest vertex distance < 20 miles.
            nearest = min(haversine_km(lat, lon, p[0], p[1]) for ring in rings for p in ring)
            if nearest / _KM_PER_MILE <= 20.0:
                hits.append(pt)
    return hits


# ---- lightning --------------------------------------------------------------

def lightning_strikes_near(strikes: Any, lat: float, lon: float, radius_miles: float) -> list[LightningStrike]:
    """Strikes within ``radius_miles`` of a point, newest first."""
    limit_km = max(0.0, float(radius_miles)) * _KM_PER_MILE
    out: list[LightningStrike] = []
    for strike in strikes or []:
        slat = getattr(strike, "lat", None) if not isinstance(strike, dict) else strike.get("lat")
        slon = getattr(strike, "lon", None) if not isinstance(strike, dict) else strike.get("lon")
        if slat is None or slon is None:
            continue
        try:
            dist = haversine_km(float(lat), float(lon), float(slat), float(slon))
        except (TypeError, ValueError):
            continue
        if dist <= limit_km:
            out.append(strike)
    out.sort(key=lambda s: float(getattr(s, "age_seconds", 0.0) if not isinstance(s, dict) else s.get("age_seconds", 0.0) or 0.0))
    return out


def lightning_jump_assessment(
    strikes: Any, lat: float, lon: float, radius_miles: float = 5.0, *,
    recent_window_seconds: float = 300.0, baseline_window_seconds: float = 1800.0,
    jump_factor: float = 2.0, min_recent_count: int = 3,
) -> dict[str, Any]:
    """Detect a rolling lightning-jump spike inside a radius.

    Compares the strike rate in the last ``recent_window_seconds`` to the prior
    baseline rate. A jump needs at least ``min_recent_count`` recent strikes and
    a rate ratio at or above ``jump_factor``. Returns explicit counts only; no
    data means count 0 and ``has_data`` False.
    """
    seq = list(strikes or [])
    near = lightning_strikes_near(seq, lat, lon, radius_miles)
    recent = 0
    baseline = 0
    for strike in near:
        try:
            age = float(getattr(strike, "age_seconds", 0.0) if not isinstance(strike, dict) else strike.get("age_seconds", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(age):
            continue
        if age <= recent_window_seconds:
            recent += 1
        elif age <= baseline_window_seconds:
            baseline += 1
    recent_minutes = max(recent_window_seconds, 1.0) / 60.0
    base_minutes = max(baseline_window_seconds - recent_window_seconds, 60.0) / 60.0
    recent_rate = recent / recent_minutes
    baseline_rate = baseline / base_minutes
    jump = False
    if recent >= max(1, int(min_recent_count)):
        if baseline == 0 or (baseline_rate > 0 and recent_rate >= baseline_rate * max(1.0, float(jump_factor))):
            jump = True
    return {
        "count": len(near),
        "recent_count": recent,
        "baseline_count": baseline,
        "recent_rate_per_min": round(recent_rate, 3),
        "baseline_rate_per_min": round(baseline_rate, 3),
        "jump": bool(jump),
        "radius_miles": float(radius_miles),
        "has_data": bool(seq),
    }


def lightning_jump_for_cell(cell: StormCellTrack, strikes: Any, *, radius_miles: float = 5.0) -> dict[str, Any]:
    return lightning_jump_assessment(strikes, float(cell.centroid_lat), float(cell.centroid_lon), radius_miles)


def should_notify_lightning(
    strikes: Any, lat: float, lon: float, *, radius_miles: float = 10.0,
    enabled: bool = True, jump_factor: float = 2.0, min_recent_count: int = 3,
) -> tuple[bool, dict[str, Any]]:
    """Notification decision for a lightning-jump spike within a radius."""
    if not enabled:
        return False, {"reason": "lightning notifications disabled"}
    assessment = lightning_jump_assessment(
        strikes, lat, lon, radius_miles, jump_factor=jump_factor, min_recent_count=min_recent_count,
    )
    if assessment["jump"]:
        return True, assessment
    assessment["reason"] = "no lightning jump"
    return False, assessment


# ---- storm-cell motion, cones and ETA --------------------------------------

def _destination_point(lat: float, lon: float, bearing_deg: float, distance_km: float) -> tuple[float, float]:
    radius = 6371.0088
    brg = math.radians(bearing_deg)
    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    d = max(0.0, float(distance_km)) / radius
    lat2 = math.asin(math.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * math.cos(brg))
    lon2 = lon1 + math.atan2(math.sin(brg) * math.sin(d) * math.cos(lat1),
                             math.cos(d) - math.sin(lat1) * math.sin(lat2))
    return math.degrees(lat2), ((math.degrees(lon2) + 540.0) % 360.0) - 180.0


def _cell_motion(cell: StormCellTrack) -> tuple[float, float, float]:
    """Return (speed_mph, heading_deg, u_kt_east, v_kt_north) for a cell."""
    speed_mph = float(getattr(cell, "speed_mph", 0.0) or 0.0)
    heading = float(getattr(cell, "heading_deg", 0.0) or 0.0)
    u_kt = float(getattr(cell, "motion_u_kt", 0.0) or 0.0)
    v_kt = float(getattr(cell, "motion_v_kt", 0.0) or 0.0)
    if (u_kt or v_kt) and not speed_mph:
        speed_kt = math.hypot(u_kt, v_kt)
        speed_mph = speed_kt * 1.15078
        heading = (math.degrees(math.atan2(u_kt, v_kt)) + 360.0) % 360.0
    elif speed_mph and not (u_kt or v_kt):
        speed_kt = speed_mph / 1.15078
        u_kt = speed_kt * math.sin(math.radians(heading))
        v_kt = speed_kt * math.cos(math.radians(heading))
    return speed_mph, heading, u_kt, v_kt


def cell_forecast_position(cell: StormCellTrack, lead_minutes: float) -> tuple[float, float]:
    """Project a cell centroid along its motion vector for a lead time."""
    _speed, _heading, u_kt, v_kt = _cell_motion(cell)
    hours = max(0.0, float(lead_minutes)) / 60.0
    east_km = u_kt * _KT_TO_KMH * hours
    north_km = v_kt * _KT_TO_KMH * hours
    lat = float(cell.centroid_lat) + north_km / _KM_PER_DEG_LAT
    coslat = max(0.1, math.cos(math.radians(float(cell.centroid_lat))))
    lon = float(cell.centroid_lon) + east_km / (_KM_PER_DEG_LON * coslat)
    return lat, ((lon + 540.0) % 360.0) - 180.0


def cell_cone_polygon(cell: StormCellTrack, lead_minutes: float, *, half_width_deg: float = 10.0,
                      radius_km: float | None = None) -> list[tuple[float, float]]:
    """Return a fan polygon for one lead time; prefers stored impact cones."""
    for cone in getattr(cell, "impact_cones", []) or []:
        if int(getattr(cone, "lead_minutes", -1)) == int(lead_minutes) and getattr(cone, "polygon", None):
            return list(cone.polygon)
    speed_mph, heading, _u, _v = _cell_motion(cell)
    if speed_mph <= 0:
        return []
    distance_km = speed_mph * 1.609344 * (max(0.0, float(lead_minutes)) / 60.0)
    base_r = float(radius_km if radius_km is not None else max(2.0, getattr(cell, "echo_top_km", 8.0) / 3.0))
    tip_lat, tip_lon = cell_forecast_position(cell, lead_minutes)
    base_lat, base_lon = float(cell.centroid_lat), float(cell.centroid_lon)
    spread = max(4.0, min(35.0, math.degrees(math.atan2(base_r + distance_km * math.tan(math.radians(half_width_deg)), max(distance_km, 1.0)))))
    ring: list[tuple[float, float]] = []
    steps = 8
    # Left edge from base to tip, arc around tip, right edge back to base.
    ring.append(_destination_point(base_lat, base_lon, (heading - 90.0) % 360.0, base_r))
    left_brg = (heading - spread) % 360.0
    ring.append(_destination_point(base_lat, base_lon, left_brg, distance_km))
    tip_brg = heading
    for i in range(steps + 1):
        brg = (tip_brg - spread + (2 * spread) * i / steps) % 360.0
        ring.append(_destination_point(tip_lat, tip_lon, brg, base_r))
    ring.append(_destination_point(base_lat, base_lon, (heading + spread) % 360.0, distance_km))
    ring.append(_destination_point(base_lat, base_lon, (heading + 90.0) % 360.0, base_r))
    # Close the polygon; Filter degenerate duplicates.
    clean: list[tuple[float, float]] = []
    for pt in ring:
        if not clean or (abs(pt[0] - clean[-1][0]) > 1e-9 or abs(pt[1] - clean[-1][1]) > 1e-9):
            clean.append(pt)
    if len(clean) >= 3 and clean[0] != clean[-1]:
        clean.append(clean[0])
    return clean


def cell_cone_intersects_point(cell: StormCellTrack, lat: float, lon: float, lead_minutes: float) -> bool:
    poly = cell_cone_polygon(cell, lead_minutes)
    if not poly:
        return False
    return point_in_ring(float(lat), float(lon), poly)


def cell_eta_to_point(cell: StormCellTrack, lat: float, lon: float) -> dict[str, Any]:
    """Estimate ETA and closest approach of a moving cell to one point."""
    speed_mph, heading, u_kt, v_kt = _cell_motion(cell)
    clat, clon = float(cell.centroid_lat), float(cell.centroid_lon)
    coslat = max(0.1, math.cos(math.radians(clat)))
    rel_east = (float(lon) - clon) * _KM_PER_DEG_LON * coslat
    rel_north = (float(lat) - clat) * _KM_PER_DEG_LAT
    vel_east = u_kt * _KT_TO_KMH   # km per hour
    vel_north = v_kt * _KT_TO_KMH
    speed2 = vel_east ** 2 + vel_north ** 2
    if speed2 <= 1e-9:
        dist_nm = haversine_km(clat, clon, float(lat), float(lon)) / 1.852
        return {"eta_minutes": None, "closest_approach_nm": round(dist_nm, 2), "bearing_deg": heading,
                "intersects_cone": False, "lead_minutes": None}
    t_hours = (rel_east * vel_east + rel_north * vel_north) / speed2
    if t_hours < 0:
        dist_nm = haversine_km(clat, clon, float(lat), float(lon)) / 1.852
        return {"eta_minutes": None, "closest_approach_nm": round(dist_nm, 2), "bearing_deg": heading,
                "intersects_cone": False, "lead_minutes": None}
    miss_east = rel_east - vel_east * t_hours
    miss_north = rel_north - vel_north * t_hours
    closest_nm = math.hypot(miss_east, miss_north) / 1.852
    eta = t_hours * 60.0
    lead = None
    cone_hit = False
    for candidate in (15, 30, 45, 60):
        if eta <= candidate + 7.5:
            lead = candidate
            cone_hit = cell_cone_intersects_point(cell, lat, lon, candidate)
            if cone_hit:
                break
    return {"eta_minutes": round(eta, 1), "closest_approach_nm": round(closest_nm, 2),
            "bearing_deg": round(heading, 1), "intersects_cone": bool(cone_hit),
            "lead_minutes": lead}


def cell_impacts_for_points(cell: StormCellTrack, points: Any, *, max_eta_minutes: float = 90.0,
                            max_approach_nm: float = 15.0) -> list[WatchImpact]:
    """Watch-list impacts for one tracked cell (sorted by ETA)."""
    impacts: list[WatchImpact] = []
    for pt in normalize_points(points):
        eta = cell_eta_to_point(cell, pt["lat"], pt["lon"])
        eta_min = eta.get("eta_minutes")
        approach = eta.get("closest_approach_nm")
        if eta_min is None or approach is None:
            continue
        if eta_min <= max_eta_minutes and approach <= max_approach_nm:
            impacts.append(WatchImpact(
                cell_id=str(getattr(cell, "cell_id", "") or ""),
                location_id=pt["id"], location_name=pt["name"],
                eta_minutes=float(eta_min), closest_approach_km=float(approach) * 1.852,
                bearing_deg=float(eta.get("bearing_deg") or 0.0),
            ))
    impacts.sort(key=lambda imp: imp.eta_minutes if imp.eta_minutes is not None else 1e9)
    return impacts


def cell_cone_intersects_points(cell: StormCellTrack, points: Any, *, lead_minutes: int = 45) -> list[dict[str, Any]]:
    """Points inside a cell's forecast cone for one lead time."""
    poly = cell_cone_polygon(cell, lead_minutes)
    if not poly:
        return []
    return [pt for pt in normalize_points(points) if point_in_ring(pt["lat"], pt["lon"], poly)]


def should_notify_cell_eta(
    cell: StormCellTrack, points: Any, *, enabled: bool = True,
    max_eta_minutes: float = 60.0, max_approach_nm: float = 15.0,
) -> tuple[bool, list[WatchImpact]]:
    """True when a tracked cell will reach a watch-list pin inside the ETA window."""
    if not enabled:
        return False, []
    impacts = cell_impacts_for_points(cell, points, max_eta_minutes=max_eta_minutes,
                                      max_approach_nm=max_approach_nm)
    return bool(impacts), impacts


def md_intersects_points(md: SpcMesoDiscussion | dict[str, Any], points: Any) -> list[dict[str, Any]]:
    rings = md_rings(md)
    if not rings:
        return []
    normalized = normalize_points(points)
    return [pt for pt in normalized if any(point_in_ring(pt["lat"], pt["lon"], ring) for ring in rings)]


def md_intersects_alert(md: SpcMesoDiscussion | dict[str, Any], alert: Any) -> bool:
    return rings_intersect(md_rings(md), alert_polygon_rings(alert))


__all__ = [
    "alert_contains_point",
    "alert_distance_miles",
    "alert_intersects_alert",
    "alert_intersects_points",
    "alert_intersects_polygons",
    "alert_polygon_groups",
    "alert_polygon_rings",
    "cell_cone_intersects_point",
    "cell_cone_intersects_points",
    "cell_cone_polygon",
    "cell_eta_to_point",
    "cell_forecast_position",
    "cell_impacts_for_points",
    "lightning_jump_assessment",
    "lightning_jump_for_cell",
    "lightning_strikes_near",
    "md_intersects_alert",
    "md_intersects_points",
    "md_rings",
    "normalize_points",
    "point_in_ring",
    "point_in_rings",
    "points_inside_alert",
    "points_near_rings",
    "rings_intersect",
    "should_notify",
    "should_notify_cell_eta",
    "should_notify_lightning",
]
