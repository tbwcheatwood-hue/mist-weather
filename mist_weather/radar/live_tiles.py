"""Keyless live 2D radar tiles, dark basemap tiles and alert geometry helpers.

No API key is needed. RainViewer supplies past + short-range nowcast composite
frames; IEM's public NEXRAD tile cache is a single-frame fallback. Esri World
Dark Gray Base (with OSM fallback) supplies the basemap. Every response is cached
on disk under the MIST cache directory. Tests inject fake HTTP sessions; nothing
here is called during import or widget construction.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

from ..contracts import AlertFeed, LiveRadarTileFrame, OfficialAlert

RAINVIEWER_INDEX_URL = "https://api.rainviewer.com/public/weather-maps.json"
RAINVIEWER_DEFAULT_HOST = "https://tilecache.rainviewer.com"
IEM_RADAR_TILE_URL = (
    "https://mesonet.agron.iastate.edu/cache/tile.py/1.0.0/nexrad-n0q-900913/{z}/{x}/{y}.png"
)
ESRI_DARK_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
)
OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = "MIST-weather/0.2 (Linux desktop weather workstation; live radar tiles)"
TILE_CACHE_MAX_FILES = 500
TILE_CACHE_MAX_BYTES = 32 * 1024 * 1024
_PRUNE_COUNTERS: dict[str, int] = {}

ALERT_COLORS = {
    "tornado_warning": "#ff3b5c",
    "severe_warning": "#ff8a3d",
    "flash_flood_warning": "#b06cff",
    "watch": "#ffd54a",
    "advisory": "#59b7ff",
    "other": "#ff9b9b",
}


class LiveTileError(RuntimeError):
    """Raised when a live tile request cannot be satisfied."""


# ---------------------------------------------------------------------------
# Disk cache helpers
# ---------------------------------------------------------------------------
def cache_root(cache: Any = None) -> Path:
    """Return a writable tile cache directory.

    Uses ``cache.cache_dir()`` when the state cache exposes it, else the
    ``MIST_CACHE_DIR`` environment variable, else ``~/.cache/mist-weather``.
    Tests pass a small stub or set the environment variable.
    """
    if cache is not None:
        fn = getattr(cache, "cache_dir", None)
        if callable(fn):
            try:
                return Path(fn())
            except Exception:
                pass
        home = getattr(cache, "home", None)
        if home:
            return Path(home) / "tile_cache"
    env = os.environ.get("MIST_CACHE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "mist-weather"


def _read_cache(path: Path, max_age_s: float | None = None) -> bytes | None:
    try:
        st = path.stat()
        if max_age_s is not None and (datetime.now(timezone.utc).timestamp() - st.st_mtime) > max_age_s:
            return None
        return path.read_bytes()
    except OSError:
        return None


def _write_cache(path: Path, data: bytes) -> None:
    if not data:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)  # type: ignore[possibly-undefined]
        except Exception:
            pass


def prune_tile_cache(
    root: str | Path,
    *,
    max_files: int = TILE_CACHE_MAX_FILES,
    max_bytes: int = TILE_CACHE_MAX_BYTES,
) -> int:
    """Remove oldest cached PNG tiles so one cache directory stays bounded.

    Returns the number of files removed. Pruning is best-effort and never raises
    on files that vanish or cannot be read concurrently.
    """
    base = Path(root)
    entries: list[tuple[float, Path, int]] = []
    total = 0
    try:
        candidates = list(base.rglob("*.png"))
    except OSError:
        return 0
    for path in candidates:
        try:
            st = path.stat()
        except OSError:
            continue
        entries.append((st.st_mtime, path, int(st.st_size)))
        total += int(st.st_size)
    if len(entries) <= max_files and total <= max_bytes:
        return 0
    entries.sort(key=lambda item: item[0])
    removed = 0
    remaining = len(entries)
    for _mtime, path, size in entries:
        if remaining <= max_files and total <= max_bytes:
            break
        try:
            path.unlink(missing_ok=True)
        except OSError:
            continue
        remaining -= 1
        total -= size
        removed += 1
    return removed


def _maybe_prune_tile_cache(root: str | Path, *, every: int = 16, **kwargs: Any) -> int:
    """Prune every ``every`` writes so normal tile loading stays cheap."""
    key = str(root)
    count = _PRUNE_COUNTERS.get(key, 0) + 1
    if count < max(1, int(every)):
        _PRUNE_COUNTERS[key] = count
        return 0
    _PRUNE_COUNTERS[key] = 0
    return prune_tile_cache(root, **kwargs)


def _http_get(session: Any, url: str, *, timeout: float = 10.0, headers: dict | None = None):
    sess = session or requests
    return sess.get(url, timeout=timeout, headers=headers or {"User-Agent": USER_AGENT})


# ---------------------------------------------------------------------------
# Live radar frame index
# ---------------------------------------------------------------------------
def _parse_rainviewer(payload: dict, *, now: datetime, limit: int) -> list[LiveRadarTileFrame]:
    radar = payload.get("radar") or {}
    host = str(payload.get("host") or RAINVIEWER_DEFAULT_HOST).rstrip("/")
    frames: list[LiveRadarTileFrame] = []
    for key, is_forecast in (("past", False), ("nowcast", True)):
        for entry in radar.get(key) or []:
            if not isinstance(entry, dict):
                continue
            try:
                ts = int(entry.get("time"))
                path = str(entry.get("path") or "")
            except (TypeError, ValueError):
                continue
            if not path.startswith("/"):
                path = "/" + path
            when = datetime.fromtimestamp(ts, tz=timezone.utc)
            # Keep the last two hours of past frames plus all nowcast frames.
            if not is_forecast and (now - when).total_seconds() > 2 * 3600 + 600:
                continue
            suffix = " +nowcast" if is_forecast else ""
            frames.append(
                LiveRadarTileFrame(
                    frame_id=f"rainviewer-{ts}{'-fc' if is_forecast else ''}",
                    timestamp=when,
                    url_template=f"{host}{path}/256/{{z}}/{{x}}/{{y}}/2/1_1.png",
                    source="rainviewer",
                    label=when.strftime("%H:%M UTC") + suffix,
                    layer="reflectivity",
                    is_forecast=is_forecast,
                    host=host,
                    tile_size=256,
                    attribution="RainViewer",
                )
            )
    frames.sort(key=lambda f: (f.timestamp or now, f.is_forecast))
    if limit > 0 and len(frames) > limit:
        frames = frames[-limit:]
    return frames


def _frames_index_path(cache: Any = None) -> Path:
    return cache_root(cache) / "live_frames_index.json"


def save_cached_frames(frames: list[LiveRadarTileFrame], cache: Any = None) -> None:
    """Persist the last successful live frame index for offline fallback."""
    if not frames:
        return
    payload = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "frames": [
            {
                "frame_id": f.frame_id,
                "timestamp": f.timestamp.isoformat() if f.timestamp else None,
                "url_template": f.url_template,
                "source": f.source,
                "label": f.label,
                "layer": f.layer,
                "is_forecast": f.is_forecast,
                "host": f.host,
                "tile_size": f.tile_size,
                "attribution": f.attribution,
            }
            for f in frames
        ],
    }
    path = _frames_index_path(cache)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_cache(path, json.dumps(payload).encode("utf-8"))
    except Exception:
        pass


def load_cached_frames(cache: Any = None, *, limit: int = 0) -> list[LiveRadarTileFrame]:
    """Load the last saved frame index and mark it explicitly as cached."""
    path = _frames_index_path(cache)
    raw = _read_cache(path, max_age_s=None)
    if not raw:
        return []
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        return []
    items = payload.get("frames") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    frames: list[LiveRadarTileFrame] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            ts_raw = item.get("timestamp")
            ts = datetime.fromisoformat(ts_raw) if ts_raw else None
            if ts is not None and ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            frame = LiveRadarTileFrame(
                frame_id=str(item.get("frame_id") or ""),
                timestamp=ts,
                url_template=str(item.get("url_template") or ""),
                source=str(item.get("source") or "rainviewer"),
                label=str(item.get("label") or "cached frame"),
                layer=str(item.get("layer") or "reflectivity"),
                is_forecast=bool(item.get("is_forecast", False)),
                host=str(item.get("host") or ""),
                tile_size=int(item.get("tile_size") or 256),
                attribution=str(item.get("attribution") or "cached radar"),
            )
        except Exception:
            continue
        if not frame.frame_id:
            continue
        if "cached" not in frame.label.lower():
            frame.label = f"{frame.label} · cached"
        if "cached" not in frame.attribution.lower():
            frame.attribution = f"{frame.attribution} (cached)"
        frames.append(frame)
    if limit and len(frames) > limit:
        frames = frames[-limit:]
    return frames


def fetch_live_radar_frames(
    session: Any = None,
    now: datetime | None = None,
    cache: Any = None,
    limit: int = 18,
    allow_cache: bool = True,
) -> list[LiveRadarTileFrame]:
    """Return live past + nowcast composite frames, or [] when unavailable.

    RainViewer is primary. If its index fails or has no frames, one IEM
    composite frame is returned. If the network is unavailable, the last
    successful frame index is returned and labelled cached. Failures with no
    cache are explicit ([]), never fake data.
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    frames: list[LiveRadarTileFrame] = []
    try:
        resp = _http_get(session, RAINVIEWER_INDEX_URL, timeout=8.0)
        if getattr(resp, "ok", False) or getattr(resp, "status_code", 0) == 200:
            payload = resp.json()
            if isinstance(payload, dict):
                frames = _parse_rainviewer(payload, now=now, limit=limit)
    except Exception:
        frames = []
    if frames:
        save_cached_frames(frames, cache)
        return frames

    # IEM fallback: one current NEXRAD base-reflectivity composite frame.
    try:
        # Touch the tile once so a dead network still reports [] rather than a frame.
        z, x, y = 5, 7, 12
        probe = _http_get(
            session,
            IEM_RADAR_TILE_URL.format(z=z, x=x, y=y),
            timeout=5.0,
            headers={"User-Agent": USER_AGENT},
        )
        if getattr(probe, "ok", False) or getattr(probe, "status_code", 0) == 200:
            when = now.replace(minute=(now.minute // 5) * 5, second=0, microsecond=0)
            frames = [
                LiveRadarTileFrame(
                    frame_id=f"iem-{int(when.timestamp())}",
                    timestamp=when,
                    url_template=IEM_RADAR_TILE_URL,
                    source="iem",
                    label="IEM NEXRAD composite · latest",
                    layer="reflectivity",
                    is_forecast=False,
                    attribution="Iowa Environmental Mesonet / NOAA NEXRAD",
                )
            ]
            save_cached_frames(frames, cache)
            return frames
    except Exception:
        pass
    if allow_cache:
        return load_cached_frames(cache, limit=limit)
    return []


def frames_to_json(frames: list[LiveRadarTileFrame]) -> str:
    return json.dumps([
        {
            "frame_id": f.frame_id,
            "timestamp": f.timestamp.isoformat() if f.timestamp else None,
            "url_template": f.url_template,
            "source": f.source,
            "label": f.label,
            "is_forecast": f.is_forecast,
        }
        for f in frames
    ])


# ---------------------------------------------------------------------------
# Tile fetching + disk cache
# ---------------------------------------------------------------------------
def _format_tile_url(template: str, x: int, y: int, z: int, *, subdomain: str = "a") -> str:
    url = template
    url = url.replace("{z}", str(int(z))).replace("{x}", str(int(x))).replace("{y}", str(int(y)))
    url = url.replace("{s}", subdomain)
    return url


def fetch_radar_tile_bytes(
    frame: LiveRadarTileFrame,
    x: int,
    y: int,
    z: int,
    *,
    session: Any = None,
    cache: Any = None,
    timeout: float = 10.0,
) -> bytes:
    """Fetch one radar tile for a frame; return b"" when unavailable."""
    url = _format_tile_url(frame.url_template, x, y, z)
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
    path = cache_root(cache) / "radar_tiles" / frame.source / f"{int(z)}" / str(int(x)) / f"{int(y)}_{digest[:12]}.png"
    cached = _read_cache(path, max_age_s=6 * 3600 if frame.is_forecast else 24 * 3600)
    if cached:
        return cached
    try:
        resp = _http_get(session, url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        code = getattr(resp, "status_code", 200)
        content = getattr(resp, "content", b"") or b""
        if code == 200 and content:
            _write_cache(path, content)
            _maybe_prune_tile_cache(cache_root(cache) / "radar_tiles" / frame.source)
            return content
    except Exception:
        pass
    # Offline fallback: serve stale cached tile bytes rather than failing.
    return _read_cache(path, max_age_s=None) or b""


def cached_radar_tile_bytes(
    frame: LiveRadarTileFrame,
    x: int,
    y: int,
    z: int,
    *,
    cache: Any = None,
) -> bytes:
    """Read a cached radar tile without touching the network (b'' when absent)."""
    url = _format_tile_url(frame.url_template, x, y, z)
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
    path = (cache_root(cache) / "radar_tiles" / frame.source / f"{int(z)}" /
            str(int(x)) / f"{int(y)}_{digest[:12]}.png")
    return _read_cache(path, max_age_s=None) or b""


def cached_basemap_tile_bytes(
    x: int,
    y: int,
    z: int,
    *,
    style: str = "dark",
    cache: Any = None,
) -> bytes:
    """Read a cached basemap tile without touching the network (b'' when absent)."""
    root = cache_root(cache) / "basemap_tiles" / ("esri_dark" if style == "dark" else "osm") / f"{int(z)}" / str(int(x))
    return _read_cache(root / f"{int(y)}.png", max_age_s=None) or b""


def fetch_basemap_tile_bytes(
    x: int,
    y: int,
    z: int,
    *,
    style: str = "dark",
    session: Any = None,
    cache: Any = None,
    timeout: float = 10.0,
) -> bytes:
    """Fetch one Esri dark-gray basemap tile, falling back to OSM; return b"" on failure."""
    # A new folder name keeps old cached Carto watermark tiles out of this path.
    root = cache_root(cache) / "basemap_tiles" / ("esri_dark" if style == "dark" else "osm") / f"{int(z)}" / str(int(x))
    path = root / f"{int(y)}.png"
    cached = _read_cache(path, max_age_s=7 * 24 * 3600)
    if cached:
        return cached
    urls: list[str] = []
    if style == "dark":
        urls.append(_format_tile_url(ESRI_DARK_URL, x, y, z))
    urls.append(_format_tile_url(OSM_TILE_URL, x, y, z))
    for url in urls:
        try:
            resp = _http_get(session, url, timeout=timeout, headers={"User-Agent": USER_AGENT})
            code = getattr(resp, "status_code", 200)
            content = getattr(resp, "content", b"") or b""
            if code == 200 and content:
                _write_cache(path, content)
                _maybe_prune_tile_cache(root.parent.parent)
                return content
        except Exception:
            continue
    # Offline fallback: serve any stale cached basemap tile.
    return _read_cache(path, max_age_s=None) or b""


# ---------------------------------------------------------------------------
# Web Mercator / distance helpers
# ---------------------------------------------------------------------------
def latlon_to_world_px(lat: float, lon: float, zoom: float) -> tuple[float, float]:
    """Slippy-tile world pixel coordinates at (possibly fractional) zoom."""
    lat = max(-85.05112878, min(85.05112878, float(lat)))
    lon = max(-180.0, min(180.0, float(lon)))
    scale = 256.0 * (2.0 ** float(zoom))
    x = (lon + 180.0) / 360.0 * scale
    lat_rad = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * scale
    return x, y


def world_px_to_latlon(x: float, y: float, zoom: float) -> tuple[float, float]:
    scale = 256.0 * (2.0 ** float(zoom))
    lon = (float(x) / scale) * 360.0 - 180.0
    n = math.pi - 2.0 * math.pi * (float(y) / scale)
    lat = math.degrees(math.atan(math.sinh(n)))
    return max(-85.05112878, min(85.05112878, lat)), max(-180.0, min(180.0, lon))


def latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    wx, wy = latlon_to_world_px(lat, lon, zoom)
    n = 2 ** int(zoom)
    return max(0, min(n - 1, int(wx // 256))), max(0, min(n - 1, int(wy // 256)))


def tile_center_latlon(tx: int, ty: int, zoom: int) -> tuple[float, float]:
    return world_px_to_latlon((tx + 0.5) * 256.0, (ty + 0.5) * 256.0, zoom)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


# ---------------------------------------------------------------------------
# Alert severity + polygon hit-testing
# ---------------------------------------------------------------------------
def alert_category(alert: OfficialAlert | Any) -> str:
    event = (getattr(alert, "event", "") or "").lower()
    if "tornado warning" in event:
        return "tornado_warning"
    if "severe thunderstorm warning" in event:
        return "severe_warning"
    if "flash flood warning" in event:
        return "flash_flood_warning"
    if "warning" in event:
        return "severe_warning"
    if "watch" in event:
        return "watch"
    if "advisory" in event or "statement" in event:
        return "advisory"
    return "other"


def alert_severity_color(alert: OfficialAlert | Any) -> str:
    return ALERT_COLORS.get(alert_category(alert), ALERT_COLORS["other"])


def _as_geometry(geometry: Any) -> dict | None:
    if isinstance(geometry, str):
        try:
            geometry = json.loads(geometry)
        except Exception:
            return None
    if isinstance(geometry, dict):
        if "type" in geometry and "coordinates" in geometry:
            return geometry
        if "geometry" in geometry:
            return _as_geometry(geometry.get("geometry"))
    return None


def geometry_polygons(geometry: Any) -> list[list[list[tuple[float, float]]]]:
    """Return GeoJSON polygons as lists of rings of (lat, lon) tuples."""
    geom = _as_geometry(geometry)
    if not geom:
        return []
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not isinstance(coords, list):
        return []
    raw_polys: list = []
    if gtype == "Polygon":
        raw_polys = [coords]
    elif gtype == "MultiPolygon":
        raw_polys = coords
    else:
        return []
    out: list[list[list[tuple[float, float]]]] = []
    for poly in raw_polys:
        if not isinstance(poly, list):
            continue
        rings: list[list[tuple[float, float]]] = []
        for ring in poly:
            if not isinstance(ring, list) or len(ring) < 3:
                continue
            pts: list[tuple[float, float]] = []
            try:
                for pos in ring:
                    pts.append((float(pos[1]), float(pos[0])))
            except (TypeError, ValueError, IndexError):
                continue
            if len(pts) >= 3:
                rings.append(pts)
        if rings:
            out.append(rings)
    return out


def point_in_ring(lat: float, lon: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        yi, xi = ring[i]
        yj, xj = ring[j]
        if ((xi > lon) != (xj > lon)) and (
            lat < (yj - yi) * (lon - xi) / ((xj - xi) or 1e-15) + yi
        ):
            inside = not inside
        j = i
    return inside


def point_in_alert(lat: float, lon: float, alert: OfficialAlert | Any) -> bool:
    geom = _as_geometry(getattr(alert, "geometry", None))
    if not geom:
        return False
    for rings in geometry_polygons(geom):
        if not rings:
            continue
        if point_in_ring(lat, lon, rings[0]):
            if all(not point_in_ring(lat, lon, hole) for hole in rings[1:]):
                return True
    return False


def find_alert_at(feed: AlertFeed | None, lat: float, lon: float) -> OfficialAlert | None:
    if feed is None:
        return None
    for alert in feed.current_alerts():
        if point_in_alert(lat, lon, alert):
            return alert
    return None


__all__ = [
    "ALERT_COLORS",
    "ESRI_DARK_URL",
    "IEM_RADAR_TILE_URL",
    "LiveTileError",
    "alert_category",
    "alert_severity_color",
    "bearing_deg",
    "cache_root",
    "cached_basemap_tile_bytes",
    "cached_radar_tile_bytes",
    "fetch_basemap_tile_bytes",
    "fetch_live_radar_frames",
    "load_cached_frames",
    "save_cached_frames",
    "fetch_radar_tile_bytes",
    "find_alert_at",
    "frames_to_json",
    "geometry_polygons",
    "haversine_km",
    "latlon_to_tile",
    "latlon_to_world_px",
    "point_in_alert",
    "point_in_ring",
    "prune_tile_cache",
    "tile_center_latlon",
    "world_px_to_latlon",
]
