"""Automated convective storm-cell detection and tracking (pure NumPy).

The detector works on the ``DerivedVolume`` grid already produced by the
historical pack and the live NEXRAD decoder. Convective cores (>= 45 dBZ by
default) are labelled with connected components, then matched frame-to-frame
with bounded motion (<= 85 mph) to produce ``StormCellTrack`` objects with
motion vectors, 15/30/45/60-minute forecast points, uncertainty cones and an
ETA/closest-approach estimate for the active user location.
"""
from __future__ import annotations

import math
from collections import deque
from datetime import datetime
from typing import Any, Iterable, Sequence

import numpy as np

from ..contracts import CellImpactCone, DerivedVolume, QUALITY_NONE, StormCellTrack, WatchImpact

CORE_DBZ = 45.0
ECHO_TOP_DBZ = 18.0
MAX_SPEED_MPH = 85.0
CORE_MIN_PIXELS = 2
TRACK_MINUTES = (15.0, 30.0, 45.0, 60.0)
MPH_TO_KNOTS = 0.868976
DEFAULT_FRAME_MINUTES = 5.0

_NM_PER_DEG_LAT = 60.0
_R_NM = 3440.065


# ---------------------------------------------------------------------------
# Geo helpers
# ---------------------------------------------------------------------------
def haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1 = math.radians(float(lat1))
    p2 = math.radians(float(lat2))
    dp = p2 - p1
    dl = math.radians(float(lon2) - float(lon1))
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * _R_NM * math.asin(min(1.0, math.sqrt(max(0.0, a)))))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing from point 1 to point 2 (0=N, 90=E)."""
    p1 = math.radians(float(lat1))
    p2 = math.radians(float(lat2))
    dl = math.radians(float(lon2) - float(lon1))
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    if abs(x) < 1e-12 and abs(y) < 1e-12:
        return 0.0
    return float((math.degrees(math.atan2(y, x)) + 360.0) % 360.0)


def destination_point(lat: float, lon: float, bearing_deg: float, distance_nm: float) -> tuple[float, float]:
    """Point reached by travelling ``distance_nm`` along ``bearing_deg``."""
    if distance_nm == 0.0:
        return float(lat), float(lon)
    p1 = math.radians(float(lat))
    l1 = math.radians(float(lon))
    theta = math.radians(float(bearing_deg))
    delta = float(distance_nm) / _R_NM
    sin_p2 = math.sin(p1) * math.cos(delta) + math.cos(p1) * math.sin(delta) * math.cos(theta)
    sin_p2 = max(-1.0, min(1.0, sin_p2))
    p2 = math.asin(sin_p2)
    l2 = l1 + math.atan2(
        math.sin(theta) * math.sin(delta) * math.cos(p1),
        math.cos(delta) - math.sin(p1) * math.sin(p2),
    )
    lon2 = (math.degrees(l2) + 540.0) % 360.0 - 180.0
    return float(math.degrees(p2)), float(lon2)


def heading_cardinal(deg: float) -> str:
    """16-point compass label for a heading."""
    names = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")
    try:
        value = float(deg)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(value):
        return "—"
    idx = int(round(((value % 360.0) / 22.5))) % 16
    return names[idx]


def motion_vector_nm_per_min(speed_mph: float, heading_deg: float) -> tuple[float, float]:
    """East/north motion components in NM per minute."""
    try:
        spd = float(speed_mph)
        hdg = float(heading_deg)
    except (TypeError, ValueError):
        return 0.0, 0.0
    if not (math.isfinite(spd) and math.isfinite(hdg)):
        return 0.0, 0.0
    speed = max(0.0, spd) * MPH_TO_KNOTS / 60.0
    h = math.radians(hdg)
    return speed * math.sin(h), speed * math.cos(h)


# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------
def _composite_grid(volume: DerivedVolume) -> np.ndarray | None:
    grid = getattr(volume, "composite_dbz", None)
    if grid is not None:
        arr = np.asarray(grid, dtype=np.float32)
        if arr.ndim == 2 and arr.size:
            return arr
    dbz = getattr(volume, "dbz", None)
    if dbz is None:
        return None
    arr = np.asarray(dbz, dtype=np.float32)
    if arr.ndim != 3 or arr.size == 0:
        return None
    finite = np.isfinite(arr)
    mx = np.max(np.where(finite, arr, -np.inf), axis=0)
    return np.where(finite.any(axis=0), mx, np.nan).astype(np.float32)


def _product_grid_2d(volume: DerivedVolume, *names: str) -> np.ndarray | None:
    """Locate a 2D product grid stored on a volume under common attribute names."""
    for name in names:
        for attr in (name, f"product_{name}", f"{name}_grid", f"composite_{name}"):
            grid = getattr(volume, attr, None)
            if grid is not None:
                arr = np.asarray(grid, dtype=np.float32)
                if arr.ndim == 2 and arr.size:
                    return arr
    return None


def _vil_proxy(peak_dbz: float, echo_top_km: float, z_min_km: float) -> float:
    """Coarse VIL estimate (kg/m^2) from peak dBZ and echo depth; 0 below 30 dBZ."""
    try:
        peak = float(peak_dbz)
        top = float(echo_top_km)
        base = float(z_min_km)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(peak) and math.isfinite(top) and math.isfinite(base)):
        return 0.0
    if peak < 30.0:
        return 0.0
    depth_m = max(0.0, top - base) * 1000.0
    z = 10.0 ** (min(75.0, peak) / 10.0)
    val = 3.44e-6 * (z ** 1.24) * depth_m
    if not math.isfinite(val):
        return 0.0
    return float(min(90.0, val))


def _gate_to_gate_shear(vel_grid: np.ndarray, ys: np.ndarray, xs: np.ndarray, gate_km: float) -> float | None:
    """Peak adjacent-gate velocity difference (kt) over the cell footprint."""
    ny, nx = vel_grid.shape
    best = 0.0
    found = False
    for y, x in zip(ys.tolist(), xs.tolist()):
        if not (0 <= y < ny and 0 <= x < nx):
            continue
        v = vel_grid[y, x]
        if not math.isfinite(float(v)):
            continue
        for dy, dx in ((0, 1), (1, 0)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < ny and 0 <= xx < nx:
                w = vel_grid[yy, xx]
                if math.isfinite(float(w)):
                    best = max(best, abs(float(v) - float(w)))
                    found = True
    return float(best) if found else None


def detect_cores(
    volume: DerivedVolume | None,
    *,
    min_dbz: float = CORE_DBZ,
    min_pixels: int = CORE_MIN_PIXELS,
) -> list[dict[str, Any]]:
    """Label >= ``min_dbz`` connected components and extract cell attributes."""
    if volume is None:
        return []
    grid = _composite_grid(volume)
    if grid is None:
        return []
    ny, nx = grid.shape
    if ny < 1 or nx < 1:
        return []
    threshold = float(min_dbz)
    mask = np.isfinite(grid) & (grid >= threshold)
    quality = getattr(volume, "composite_quality", None)
    if quality is not None:
        try:
            q = np.asarray(quality)
            if q.shape == grid.shape:
                mask &= q != QUALITY_NONE
        except Exception:
            pass
    if not np.any(mask):
        return []
    visited = np.zeros((ny, nx), dtype=bool)
    cells: list[dict[str, Any]] = []
    lat_min, lat_max = float(volume.lat_min), float(volume.lat_max)
    lon_min, lon_max = float(volume.lon_min), float(volume.lon_max)
    dbz_vol = np.asarray(volume.dbz, dtype=np.float32) if getattr(volume, "dbz", None) is not None else None
    z_min, z_max = float(volume.z_min_km), float(volume.z_max_km)
    nz = int(getattr(volume, "nz", 0) or 0)
    dz_km = float(getattr(volume, "dz_km", 1.0) or 1.0)
    vil_grid = None
    if dbz_vol is not None and dbz_vol.ndim == 3 and nz > 0:
        z_lin = np.power(10.0, np.clip(np.nan_to_num(dbz_vol, nan=-30.0), 0.0, 75.0) / 10.0)
        vil_grid = np.nansum(3.44e-6 * np.power(np.clip(z_lin, 0.0, 1e12), 1.24) * (dz_km * 1000.0), axis=0)
        vil_grid = np.where(np.any(np.isfinite(dbz_vol) & (dbz_vol >= 18.0), axis=0), vil_grid, np.nan)
    cc_grid = _product_grid_2d(volume, "cc")
    vel_grid = _product_grid_2d(volume, "velocity")
    mesh_grid = _product_grid_2d(volume, "mesh")

    for sy in range(ny):
        for sx in range(nx):
            if not mask[sy, sx] or visited[sy, sx]:
                continue
            comp: list[tuple[int, int]] = []
            queue: deque[tuple[int, int]] = deque([(sy, sx)])
            visited[sy, sx] = True
            while queue:
                y, x = queue.popleft()
                comp.append((y, x))
                for dy in (-1, 0, 1):
                    yy = y + dy
                    if yy < 0 or yy >= ny:
                        continue
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        xx = x + dx
                        if xx < 0 or xx >= nx:
                            continue
                        if mask[yy, xx] and not visited[yy, xx]:
                            visited[yy, xx] = True
                            queue.append((yy, xx))
            if len(comp) < max(1, int(min_pixels)):
                continue
            ys = np.array([p[0] for p in comp], dtype=np.int32)
            xs = np.array([p[1] for p in comp], dtype=np.int32)
            vals = grid[ys, xs].astype(np.float32)
            peak = float(np.max(vals))
            weights = np.clip(vals - threshold + 1.0, 0.5, None)
            wsum = float(np.sum(weights)) or 1.0
            cy = float(np.sum(ys * weights) / wsum)
            cx = float(np.sum(xs * weights) / wsum)
            lat = lat_min + (cy / max(1, ny - 1)) * (lat_max - lat_min)
            lon = lon_min + (cx / max(1, nx - 1)) * (lon_max - lon_min)
            # Echo top: highest level where any core column still has echo.
            echo_top = z_min
            if dbz_vol is not None and dbz_vol.ndim == 3 and nz > 1:
                col = np.where(np.isfinite(dbz_vol[:, ys, xs]), dbz_vol[:, ys, xs], -np.inf)
                profile = np.max(col, axis=1)
                hits = np.where(np.isfinite(profile) & (profile >= ECHO_TOP_DBZ))[0]
                if hits.size == 0:
                    hits = np.where(np.isfinite(profile) & (profile >= threshold))[0]
                if hits.size:
                    iz = int(hits[-1])
                    echo_top = z_min + (iz / max(1, nz - 1)) * (z_max - z_min)
            vil = None
            if vil_grid is not None:
                vv = np.asarray(vil_grid[ys, xs], dtype=np.float32)
                vv = vv[np.isfinite(vv)]
                if vv.size:
                    vil = float(vv.max())
            if vil is None or not math.isfinite(vil):
                vil = _vil_proxy(peak, echo_top, z_min)
            mesh = None
            if mesh_grid is not None:
                mv_arr = np.asarray(mesh_grid[ys, xs], dtype=np.float32)
                mv_arr = mv_arr[np.isfinite(mv_arr)]
                mesh = float(mv_arr.max()) if mv_arr.size else None
            min_cc = None
            if cc_grid is not None:
                cv_arr = np.asarray(cc_grid[ys, xs], dtype=np.float32)
                cv_arr = cv_arr[np.isfinite(cv_arr)]
                min_cc = float(cv_arr.min()) if cv_arr.size else None
            shear = None
            if vel_grid is not None:
                shear = _gate_to_gate_shear(vel_grid, ys, xs, dz_km)
            cells.append({
                "lat": float(lat),
                "lon": float(lon),
                "peak_dbz": peak,
                "echo_top_km": float(echo_top),
                "size_px": len(comp),
                "pixels": comp,
                "vil": float(vil) if vil is not None and math.isfinite(vil) else 0.0,
                "mesh_in": mesh,
                "min_cc": min_cc,
                "cc_drop": bool(min_cc is not None and min_cc < 0.85 and peak >= 40.0),
                "gate_to_gate_shear_kt": shear,
            })
    cells.sort(key=lambda c: (-c["peak_dbz"], -c["size_px"], c["lat"], c["lon"]))
    return cells


# ---------------------------------------------------------------------------
# Track / cone geometry
# ---------------------------------------------------------------------------
def build_track_points(
    lat: float,
    lon: float,
    speed_mph: float,
    heading_deg: float,
    minutes: Sequence[float] = TRACK_MINUTES,
) -> list[tuple[float, float, float]]:
    """Forecast centroids at 15/30/45/60 minutes: ``(lat, lon, minutes)``."""
    nm_per_min = max(0.0, float(speed_mph)) * MPH_TO_KNOTS / 60.0
    pts: list[tuple[float, float, float]] = []
    for m in minutes:
        d = nm_per_min * float(m)
        plat, plon = destination_point(lat, lon, heading_deg, d)
        pts.append((float(plat), float(plon), float(m)))
    return pts


def build_cone_polygon(
    lat: float,
    lon: float,
    speed_mph: float,
    heading_deg: float,
    *,
    minutes: Sequence[float] = TRACK_MINUTES,
    start_half_width_nm: float = 2.5,
    spread_deg: float = 22.0,
) -> list[tuple[float, float]]:
    """Closed swept forecast cone polygon from origin to the last track point."""
    nm_per_min = max(0.0, float(speed_mph)) * MPH_TO_KNOTS / 60.0
    spread = math.tan(math.radians(float(spread_deg)))
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []
    # Small initial extent at the cell's current position.
    dl, dr = destination_point(lat, lon, heading_deg - 90.0, start_half_width_nm)
    rl, rr = destination_point(lat, lon, heading_deg + 90.0, start_half_width_nm)
    left.append((dl, dr))
    right.append((rl, rr))
    for m in minutes:
        dist_nm = nm_per_min * float(m)
        clat, clon = destination_point(lat, lon, heading_deg, dist_nm)
        half = start_half_width_nm + dist_nm * spread
        llat, llon = destination_point(clat, clon, heading_deg - 90.0, half)
        rlat, rlon = destination_point(clat, clon, heading_deg + 90.0, half)
        left.append((llat, llon))
        right.append((rlat, rlon))
    return left + list(reversed(right))


def closest_approach(
    lat: float,
    lon: float,
    speed_mph: float,
    heading_deg: float,
    target_lat: float,
    target_lon: float,
    *,
    horizon_minutes: float = 60.0,
) -> tuple[float | None, float | None]:
    """Return ``(eta_minutes, closest_approach_nm)`` for a moving cell.

    The calculation is linear in a local NM tangent plane. ETA is ``None``
    when the cell is stationary, already past the location, or never gets
    closer.
    """
    values = (lat, lon, speed_mph, heading_deg, target_lat, target_lon)
    try:
        vals = [float(v) for v in values]
    except (TypeError, ValueError):
        return None, None
    if not all(math.isfinite(v) for v in vals):
        return None, None
    lat, lon, speed_mph, heading_deg, target_lat, target_lon = vals
    cur_nm = haversine_nm(lat, lon, target_lat, target_lon)
    speed = max(0.0, float(speed_mph))
    if speed < 0.5:
        return None, float(cur_nm)
    # Target relative to cell in east/north NM.
    e_nm = (float(target_lon) - float(lon)) * math.cos(math.radians(float(lat))) * _NM_PER_DEG_LAT
    n_nm = (float(target_lat) - float(lat)) * _NM_PER_DEG_LAT
    ux, uy = motion_vector_nm_per_min(speed, heading_deg)
    speed_nm_per_min = math.hypot(ux, uy)
    if speed_nm_per_min < 1e-9:
        return None, float(cur_nm)
    # Unit motion direction; project the target onto the track in NM.
    unx, uny = ux / speed_nm_per_min, uy / speed_nm_per_min
    along_nm = e_nm * unx + n_nm * uny
    if along_nm <= 0.0:
        return None, float(cur_nm)
    horizon_nm = speed_nm_per_min * float(horizon_minutes)
    s_nm = min(along_nm, horizon_nm)
    px, py = unx * s_nm, uny * s_nm
    closest_nm = math.hypot(e_nm - px, n_nm - py)
    if closest_nm >= cur_nm - 0.25:
        return None, float(closest_nm)
    eta = (along_nm / speed_nm_per_min) if along_nm <= horizon_nm + 1e-9 else None
    return (float(eta) if eta is not None else None), float(closest_nm)


def build_fan_cones(
    lat: float,
    lon: float,
    speed_mph: float,
    heading_deg: float,
    *,
    leads: Sequence[int] = (15, 30, 45, 60),
    start_half_width_nm: float = 2.5,
    spread_deg: float = 22.0,
) -> list[CellImpactCone]:
    """Forecast motion fan polygons for 15/30/45/60-minute lead times."""
    cones: list[CellImpactCone] = []
    nm_per_min = max(0.0, float(speed_mph)) * MPH_TO_KNOTS / 60.0
    spread = math.tan(math.radians(float(spread_deg)))
    for lead in leads:
        dist_nm = nm_per_min * float(lead)
        clat, clon = destination_point(lat, lon, heading_deg, dist_nm)
        half = start_half_width_nm + dist_nm * spread
        left: list[tuple[float, float]] = []
        right: list[tuple[float, float]] = []
        steps = max(1, int(lead) // 5)
        for i in range(steps + 1):
            frac = i / steps
            d = dist_nm * frac
            plat, plon = destination_point(lat, lon, heading_deg, d)
            hw = start_half_width_nm + d * spread
            left.append(destination_point(plat, plon, heading_deg - 90.0, hw))
            right.append(destination_point(plat, plon, heading_deg + 90.0, hw))
        cones.append(CellImpactCone(
            lead_minutes=int(lead),
            polygon=left + list(reversed(right)),
            centroid_lat=float(clat), centroid_lon=float(clon),
            radius_km=float(half * 1.852),
        ))
    return cones


def point_in_polygon(lat: float, lon: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon on (lat, lon) vertices."""
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def lightning_jump_rate(
    strike_times: Sequence[float],
    now_ts: float,
    *,
    window_minutes: float = 5.0,
    baseline_minutes: float = 30.0,
    jump_ratio: float = 2.0,
    min_rate: float = 1.5,
) -> tuple[float, bool]:
    """Rolling lightning rate (strikes/min) and jump-spike flag for one cell."""
    window_min = max(1e-6, float(window_minutes))
    window_s = max(1.0, window_min * 60.0)
    baseline_min = max(window_min, float(baseline_minutes))
    base_s = baseline_min * 60.0
    now_f = float(now_ts)
    times: list[float] = []
    for t in strike_times or []:
        try:
            tf = float(t)
        except (TypeError, ValueError):
            continue
        if math.isfinite(tf):
            times.append(tf)
    recent = [t for t in times if now_f - window_s < t <= now_f]
    earlier = [t for t in times if now_f - base_s < t <= now_f - window_s]
    rate = len(recent) / window_min
    base_minutes = max(1e-6, baseline_min - window_min)
    base_rate = len(earlier) / base_minutes
    if len(recent) < 3:
        return float(rate), False
    jumped = rate >= min_rate and (base_rate <= 0.0 or rate >= jump_ratio * base_rate)
    return float(rate), bool(jumped)


def attach_lightning_jump(
    tracks: Sequence[StormCellTrack],
    strikes: Iterable[Any],
    *,
    now_ts: float | None = None,
    radius_km: float = 12.0,
) -> list[StormCellTrack]:
    """Attach rolling lightning-jump rate to each cell from nearby strikes.

    Strikes may be ``LightningStrike`` objects (lat/lon/timestamp_utc/age_seconds)
    or ``(lat, lon, epoch_seconds)`` tuples. Returns the same list.
    """
    if now_ts is None:
        now_ts = math.floor(datetime.now().timestamp())
    parsed: list[tuple[float, float, float]] = []
    for s in strikes or []:
        try:
            if isinstance(s, (tuple, list)) and len(s) >= 3:
                parsed.append((float(s[0]), float(s[1]), float(s[2])))
                continue
            slat, slon = float(getattr(s, "lat", 0.0)), float(getattr(s, "lon", 0.0))
            ts = getattr(s, "timestamp_utc", None)
            if ts is not None:
                parsed.append((slat, slon, float(ts.timestamp())))
            else:
                parsed.append((slat, slon, float(now_ts) - float(getattr(s, "age_seconds", 0.0) or 0.0)))
        except (TypeError, ValueError, AttributeError):
            continue
    for tr in tracks:
        times = [
            ts for slat, slon, ts in parsed
            if haversine_nm(tr.centroid_lat, tr.centroid_lon, slat, slon) * 1.852 <= radius_km
        ]
        rate, flag = lightning_jump_rate(times, float(now_ts))
        tr.lightning_jump_rate = rate
        tr.lightning_jump_flag = flag
    return list(tracks)


def compute_watch_impacts(
    tracks: Sequence[StormCellTrack],
    locations: Iterable[Any],
    *,
    horizon_minutes: float = 60.0,
) -> list[WatchImpact]:
    """ETA and closest approach from each cell to each watch-list location.

    Locations may be objects with ``id``/``name``/``lat``/``lon`` or tuples
    ``(id, name, lat, lon)``. Results are also appended to each track's
    ``watch_impacts`` list.
    """
    parsed: list[tuple[str, str, float, float]] = []
    for loc in locations or []:
        try:
            if isinstance(loc, (tuple, list)) and len(loc) >= 4:
                parsed.append((str(loc[0]), str(loc[1]), float(loc[2]), float(loc[3])))
                continue
            parsed.append((
                str(getattr(loc, "id", "")),
                str(getattr(loc, "name", "") or getattr(loc, "label", "")),
                float(getattr(loc, "lat")),
                float(getattr(loc, "lon")),
            ))
        except (TypeError, ValueError, AttributeError):
            continue
    impacts: list[WatchImpact] = []
    for tr in tracks:
        fresh: list[WatchImpact] = []
        for lid, lname, llat, llon in parsed:
            eta, closest_nm = closest_approach(
                tr.centroid_lat, tr.centroid_lon, tr.speed_mph, tr.heading_deg,
                llat, llon, horizon_minutes=horizon_minutes,
            )
            bearing = initial_bearing_deg(tr.centroid_lat, tr.centroid_lon, llat, llon)
            if not math.isfinite(bearing):
                bearing = 0.0
            impact = WatchImpact(
                cell_id=tr.cell_id, location_id=lid, location_name=lname,
                eta_minutes=eta,
                closest_approach_km=None if closest_nm is None else float(closest_nm) * 1.852,
                bearing_deg=float(bearing),
            )
            impacts.append(impact)
            fresh.append(impact)
        # Replace stale watch impacts for this cell with the freshest set.
        tr.watch_impacts = fresh
        eta_impacts = [w for w in fresh if w.eta_minutes is not None]
        if eta_impacts:
            best = min(eta_impacts, key=lambda w: w.eta_minutes)
            tr.eta_minutes = float(best.eta_minutes)
            if best.closest_approach_km is not None:
                tr.closest_approach_nm = float(best.closest_approach_km) / 1.852
    return impacts


def format_cell_badge(track: StormCellTrack) -> str:
    """Compact floating badge text, e.g. ``KFTG-04 · 64 dBZ · SE 28 mph``."""
    return (
        f"{track.cell_id} · {track.peak_dbz:.0f} dBZ · "
        f"{heading_cardinal(track.heading_deg)} {track.speed_mph:.0f} mph"
    )


def _location_latlon(location: Any) -> tuple[float, float] | None:
    if location is None:
        return None
    if isinstance(location, (tuple, list)) and len(location) >= 2:
        try:
            return float(location[0]), float(location[1])
        except (TypeError, ValueError):
            return None
    lat = getattr(location, "lat", None)
    lon = getattr(location, "lon", None)
    if lat is None or lon is None:
        return None
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
class StormCellTracker:
    """Frame-to-frame tracker assigning stable ``<RADAR_ID>-NN`` IDs."""

    def __init__(
        self,
        radar_id: str = "KTLX",
        *,
        min_dbz: float = CORE_DBZ,
        max_speed_mph: float = MAX_SPEED_MPH,
    ):
        self.radar_id = (radar_id or "KTLX").strip().upper()
        self.min_dbz = float(min_dbz)
        self.max_speed_mph = float(max_speed_mph)
        self._prev: list[dict[str, Any]] = []
        self._next_id = 1
        self._last_time: datetime | None = None

    def reset(self) -> None:
        self._prev = []
        self._next_id = 1
        self._last_time = None

    def _new_id(self) -> str:
        cid = f"{self.radar_id}-{self._next_id:02d}"
        self._next_id += 1
        return cid

    def _dt_hours(self, scan_time: datetime | None) -> tuple[float, bool]:
        if scan_time is not None and self._last_time is not None:
            try:
                dt = (scan_time - self._last_time).total_seconds() / 3600.0
                if dt > 0.0:
                    return dt, True
            except Exception:
                pass
        return DEFAULT_FRAME_MINUTES / 60.0, False

    def update(
        self,
        volume: DerivedVolume | None,
        *,
        scan_time: datetime | None = None,
        location: Any = None,
        min_dbz: float | None = None,
    ) -> list[StormCellTrack]:
        """Detect and track cells in one frame; returns the new track list."""
        cores = detect_cores(
            volume,
            min_dbz=self.min_dbz if min_dbz is None else float(min_dbz),
        )
        dt_hours, _has_dt = self._dt_hours(scan_time)
        max_disp_nm = self.max_speed_mph * MPH_TO_KNOTS * dt_hours
        # Match nearest previous cells with a physically bounded displacement.
        pairs: list[tuple[float, int, int]] = []
        for ci, core in enumerate(cores):
            for pi, prev in enumerate(self._prev):
                dist = haversine_nm(prev["lat"], prev["lon"], core["lat"], core["lon"])
                if dist <= max_disp_nm + 6.0:
                    pairs.append((dist, ci, pi))
        pairs.sort(key=lambda p: p[0])
        matched_core: dict[int, int] = {}
        used_prev: set[int] = set()
        for dist, ci, pi in pairs:
            if ci in matched_core or pi in used_prev:
                continue
            matched_core[ci] = pi
            used_prev.add(pi)

        tracks: list[StormCellTrack] = []
        new_prev: list[dict[str, Any]] = []
        for ci, core in enumerate(cores):
            lat, lon = float(core["lat"]), float(core["lon"])
            speed_mph = 0.0
            heading = 0.0
            cell_id: str
            if ci in matched_core:
                prev = self._prev[matched_core[ci]]
                cell_id = prev["cell_id"]
                dist_nm = haversine_nm(prev["lat"], prev["lon"], lat, lon)
                speed_mph = dist_nm / max(1e-9, dt_hours)
                if speed_mph > self.max_speed_mph:
                    speed_mph = min(speed_mph, self.max_speed_mph)
                if dist_nm > 0.15:
                    heading = initial_bearing_deg(prev["lat"], prev["lon"], lat, lon)
                else:
                    heading = float(prev.get("heading_deg", 0.0))
                    speed_mph = float(prev.get("speed_mph", 0.0))
            else:
                cell_id = self._new_id()
                prev_heading = 0.0
                heading = prev_heading
            track_pts = build_track_points(lat, lon, speed_mph, heading)
            cone = build_cone_polygon(lat, lon, speed_mph, heading)
            eta, closest = None, None
            loc = _location_latlon(location)
            if loc is not None:
                eta, closest = closest_approach(lat, lon, speed_mph, heading, loc[0], loc[1])
            u_nm, v_nm = motion_vector_nm_per_min(speed_mph, heading)
            track = StormCellTrack(
                cell_id=cell_id,
                centroid_lat=lat,
                centroid_lon=lon,
                peak_dbz=float(core["peak_dbz"]),
                echo_top_km=float(core["echo_top_km"]),
                speed_mph=float(speed_mph),
                heading_deg=float(heading),
                track_points=track_pts,
                cone_polygon=cone,
                eta_minutes=eta,
                closest_approach_nm=closest,
                motion_u_kt=float(u_nm * 60.0),
                motion_v_kt=float(v_nm * 60.0),
                vil=float(core.get("vil", 0.0) or 0.0),
                mesh_in=core.get("mesh_in"),
                gate_to_gate_shear_kt=core.get("gate_to_gate_shear_kt"),
                cc_drop=bool(core.get("cc_drop", False)),
                min_cc=core.get("min_cc"),
                impact_cones=build_fan_cones(lat, lon, speed_mph, heading),
                product_values={
                    "peak_dbz": float(core["peak_dbz"]),
                    "vil": float(core.get("vil", 0.0) or 0.0),
                },
            )
            tracks.append(track)
            new_prev.append({
                "cell_id": cell_id,
                "lat": lat,
                "lon": lon,
                "peak_dbz": float(core["peak_dbz"]),
                "echo_top_km": float(core["echo_top_km"]),
                "speed_mph": float(speed_mph),
                "heading_deg": float(heading),
            })
        self._prev = new_prev
        if scan_time is not None:
            self._last_time = scan_time
        tracks.sort(key=lambda t: t.cell_id)
        return tracks

    def update_watch_impacts(self, tracks: Sequence[StormCellTrack], locations: Iterable[Any]) -> list[WatchImpact]:
        """Attach watch-list ETA impacts to tracked cells."""
        return compute_watch_impacts(tracks, locations)

    def update_lightning(self, tracks: Sequence[StormCellTrack], strikes: Iterable[Any], *,
                         now_ts: float | None = None) -> list[StormCellTrack]:
        """Attach rolling lightning-jump rates to tracked cells."""
        return attach_lightning_jump(tracks, strikes, now_ts=now_ts)

    def track_sequence(
        self,
        volumes: Iterable[DerivedVolume | None],
        *,
        times: Sequence[datetime | None] | None = None,
        location: Any = None,
    ) -> list[list[StormCellTrack]]:
        """Track cells across a sequence of frames."""
        out: list[list[StormCellTrack]] = []
        seq = list(volumes)
        for i, vol in enumerate(seq):
            t = times[i] if times is not None and i < len(times) else None
            out.append(self.update(vol, scan_time=t, location=location))
        return out


def track_volume_sequence(
    volumes: Iterable[DerivedVolume | None],
    *,
    radar_id: str = "KTLX",
    times: Sequence[datetime | None] | None = None,
    location: Any = None,
    min_dbz: float = CORE_DBZ,
) -> list[list[StormCellTrack]]:
    """Convenience wrapper around ``StormCellTracker.track_sequence``."""
    tracker = StormCellTracker(radar_id, min_dbz=min_dbz)
    return tracker.track_sequence(volumes, times=times, location=location)


__all__ = [
    "CORE_DBZ",
    "ECHO_TOP_DBZ",
    "MAX_SPEED_MPH",
    "TRACK_MINUTES",
    "StormCellTracker",
    "attach_lightning_jump",
    "build_cone_polygon",
    "build_fan_cones",
    "build_track_points",
    "closest_approach",
    "compute_watch_impacts",
    "detect_cores",
    "destination_point",
    "format_cell_badge",
    "haversine_nm",
    "heading_cardinal",
    "initial_bearing_deg",
    "lightning_jump_rate",
    "motion_vector_nm_per_min",
    "point_in_polygon",
    "track_volume_sequence",
]
