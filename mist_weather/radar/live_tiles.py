"""Keyless live 2D radar tiles, dark basemap tiles and alert geometry helpers.

No API key is needed. Iowa Environmental Mesonet (IEM) supplies the CONUS
NEXRAD composite frames through its TMS tile service (``ridge::USCOMP-N0Q``)
and WMS-T endpoints, plus single-site products (``ridge::{SITE}-N0B``). The
NOAA MRMS public S3 bucket is an optional ingestion path that degrades
explicitly when no GRIB2 decoder is installed. Esri World Dark Gray Base (with
OSM fallback) supplies the basemap. Every response is cached on disk under the
MIST cache directory. Tests inject fake HTTP sessions; nothing here is called
during import or widget construction.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

from ..contracts import AlertFeed, LiveRadarTileFrame, OfficialAlert

IEM_TMS_BASE = "https://mesonet.agron.iastate.edu/c/tile.py/1.0.0/"
IEM_TMS_CONUS_TEMPLATE = IEM_TMS_BASE + "ridge::USCOMP-N0Q-{ts}/{z}/{x}/{y}.png"
IEM_TMS_SITE_TEMPLATE = IEM_TMS_BASE + "ridge::{site}-N0B-{ts}/{z}/{x}/{y}.png"
IEM_WMS_BASE = "https://mesonet.agron.iastate.edu/cgi-bin/"
IEM_WMS_N0Q = IEM_WMS_BASE + "n0q-t.cgi"
IEM_WMS_RIDGE = IEM_WMS_BASE + "ridge.cgi"
IEM_WMS_EET = IEM_WMS_BASE + "eet.cgi"
MRMS_BUCKET_URL = "https://noaa-mrms-pds.s3.amazonaws.com"
ESRI_DARK_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
)
OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = "MIST-weather/0.3 (Linux desktop weather workstation; live radar tiles)"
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
# Live radar frame index (IEM TMS / WMS-T)
# ---------------------------------------------------------------------------
IEM_FRAME_INTERVAL_SECONDS = 300
IEM_MAX_FRAME_AGE_SECONDS = 2 * 3600


def iem_timestamp(ts: datetime) -> str:
    """Format one UTC frame timestamp for IEM ridge tile keys (YYYYmmddHHMM)."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).strftime("%Y%m%d%H%M")


def iem_conus_tile_url(ts: datetime, *, z: int = 5, x: int = 7, y: int = 12) -> str:
    return _format_tile_url(IEM_TMS_CONUS_TEMPLATE.replace("{ts}", iem_timestamp(ts)), x, y, z)


def iem_site_tile_url(site: str, ts: datetime, *, z: int = 5, x: int = 7, y: int = 12) -> str:
    clean = "".join(ch for ch in (site or "KTLX").upper() if ch.isalnum())[:4] or "KTLX"
    return _format_tile_url(IEM_TMS_SITE_TEMPLATE.replace("{site}", clean).replace("{ts}", iem_timestamp(ts)), x, y, z)


def iem_wms_url(
    endpoint: str,
    *,
    layer: str = "nexrad-n0q",
    ts: datetime | None = None,
    width: int = 1024,
    height: int = 1024,
    bbox: tuple[float, float, float, float] = (-130.0, 20.0, -60.0, 55.0),
) -> str:
    """Build one IEM WMS-T GetMap URL for CONUS composites or single sites."""
    base = {
        "n0q": IEM_WMS_N0Q,
        "ridge": IEM_WMS_RIDGE,
        "eet": IEM_WMS_EET,
    }.get(endpoint, IEM_WMS_BASE + endpoint)
    params: dict[str, Any] = {
        "service": "WMS", "version": "1.1.1", "request": "GetMap",
        "layers": layer, "styles": "", "format": "image/png",
        "width": int(width), "height": int(height),
        "srs": "EPSG:4326", "bbox": ",".join(f"{v:.4f}" for v in bbox),
    }
    if ts is not None:
        params["time"] = ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return base + "?" + urlencode(params)


def build_iem_frames(
    *,
    now: datetime,
    limit: int = 18,
    site: str = "",
    interval_seconds: int = IEM_FRAME_INTERVAL_SECONDS,
    max_age_seconds: int = IEM_MAX_FRAME_AGE_SECONDS,
) -> list[LiveRadarTileFrame]:
    """Build deterministic recent IEM composite frame metadata.

    Frames are aligned to the IEM 5-minute ridge cadence. No network is used:
    the caller probes the newest tile once before accepting the list.
    """
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    step = max(60, int(interval_seconds))
    aligned_epoch = int(now.timestamp()) // step * step
    aligned = datetime.fromtimestamp(aligned_epoch, tz=timezone.utc)
    count = max(1, int(limit))
    frames: list[LiveRadarTileFrame] = []
    site_clean = "".join(ch for ch in (site or "").upper() if ch.isalnum())[:4]
    for i in range(count - 1, -1, -1):
        ts = aligned - timedelta(seconds=step * i)
        if (now - ts).total_seconds() > max_age_seconds + 600:
            continue
        if site_clean:
            template = IEM_TMS_SITE_TEMPLATE.replace("{site}", site_clean).replace("{ts}", iem_timestamp(ts))
            label = f"{site_clean} N0B {ts:%H:%M} UTC"
            frame_id = f"iem-{site_clean.lower()}-{int(ts.timestamp())}"
            attribution = "Iowa Environmental Mesonet / NOAA NEXRAD"
        else:
            template = IEM_TMS_CONUS_TEMPLATE.replace("{ts}", iem_timestamp(ts))
            label = f"IEM NEXRAD composite {ts:%H:%M} UTC"
            frame_id = f"iem-{int(ts.timestamp())}"
            attribution = "Iowa Environmental Mesonet / NOAA NEXRAD"
        frames.append(
            LiveRadarTileFrame(
                frame_id=frame_id,
                timestamp=ts,
                url_template=template,
                source="iem",
                label=label,
                layer="reflectivity",
                is_forecast=False,
                host="https://mesonet.agron.iastate.edu",
                tile_size=256,
                attribution=attribution,
            )
        )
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
                source=str(item.get("source") or "iem"),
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
    *,
    site: str = "",
    timeout: float = 8.0,
) -> list[LiveRadarTileFrame]:
    """Return recent IEM NEXRAD composite frames, or [] when unavailable.

    IEM TMS is the primary source. One tile of the newest frame is probed so a
    dead network returns [] instead of imaginary frames. If the network is
    unavailable, the last successful frame index is returned and labelled
    cached. Failures with no cache are explicit ([]), never fake data.
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    candidate_frames = build_iem_frames(now=now, limit=limit, site=site)
    # Probe newest to oldest: the newest 5-minute slot may not be uploaded yet.
    for idx in range(len(candidate_frames) - 1, -1, -1):
        probe_frame = candidate_frames[idx]
        try:
            probe = _http_get(
                session, _format_tile_url(probe_frame.url_template, 7, 12, 5),
                timeout=timeout, headers={"User-Agent": USER_AGENT},
            )
            if getattr(probe, "ok", False) or getattr(probe, "status_code", 0) == 200:
                working = candidate_frames[:idx + 1]
                save_cached_frames(working, cache)
                return working[-limit:] if limit else working
        except Exception:
            continue
        finally:
            close = getattr(locals().get("probe"), "close", None)
            if callable(close):
                try:
                    close()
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
                    lat, lon = float(pos[1]), float(pos[0])
                    if not (math.isfinite(lat) and math.isfinite(lon)):
                        raise ValueError("non-finite coordinate")
                    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                        raise ValueError("out-of-range coordinate")
                    pts.append((lat, lon))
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


# ---------------------------------------------------------------------------
# Optional NOAA MRMS S3 ingestion (2-minute CONUS grids)
# ---------------------------------------------------------------------------
MRMS_PRODUCTS: dict[str, str] = {
    "reflectivity": "CONUS/MergedReflectivityQCComposite_00.50",
    "rotation": "CONUS/RotationTrackML60min_00.50",
    "mesh": "CONUS/MESH_00.50",
}


class MrmsUnavailableError(RuntimeError):
    """MRMS ingestion is unavailable (no decoder, no data or network error)."""

    def __init__(self, message: str, *, kind: str = "unavailable"):
        super().__init__(message)
        self.kind = kind


class _MrmsGrid:
    """Small container for one decoded MRMS grid."""

    def __init__(self, product: str, key: str, values: Any, *, lat_min: float = 20.0,
                 lat_max: float = 55.0, lon_min: float = -130.0, lon_max: float = -60.0,
                 units: str = "", valid_time: datetime | None = None):
        self.product = product
        self.key = key
        self.values = values
        self.lat_min = lat_min
        self.lat_max = lat_max
        self.lon_min = lon_min
        self.lon_max = lon_max
        self.units = units
        self.valid_time = valid_time
        self.source = "NOAA MRMS (noaa-mrms-pds)"


def mrms_decoder_available() -> bool:
    """True when an optional GRIB2 decoder library is installed."""
    import importlib.util

    return any(importlib.util.find_spec(name) is not None for name in ("cfgrib", "eccodes", "pygrib"))


def _parse_mrms_time(key: str) -> datetime | None:
    import re

    m = re.search(r"MRMS_[^/]*?_(\d{8})-(\d{6})", key)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def find_latest_mrms_key(
    product: str = "reflectivity",
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 10.0,
) -> tuple[str, str, datetime | None]:
    """Resolve the newest MRMS object key/URL for one product prefix."""
    prefix_base = MRMS_PRODUCTS.get(product)
    if not prefix_base:
        raise MrmsUnavailableError(f"Unknown MRMS product: {product!r}", kind="unknown_product")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    sess = session or requests
    import xml.etree.ElementTree as ET

    # NOAA MRMS keys use YYYYMMDD; older mirrors/layouts use YYYY/MM/DD.
    keys: list[str] = []
    last_error = ""
    last_code = 0
    for prefix in (f"{prefix_base}/{now:%Y%m%d}/", f"{prefix_base}/{now:%Y/%m/%d}/"):
        url = MRMS_BUCKET_URL + "/?" + urlencode({"list-type": "2", "prefix": prefix, "max-keys": "1000"})
        try:
            resp = sess.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        except Exception as exc:
            last_error = str(exc)
            last_code = 0
            continue
        last_code = getattr(resp, "status_code", 0)
        if last_code != 200:
            last_error = f"HTTP {last_code}"
            continue
        raw = getattr(resp, "content", b"") or b""
        upper = raw.upper()
        if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
            raise MrmsUnavailableError("MRMS listing contained a DTD", kind="parse")
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            raise MrmsUnavailableError(f"MRMS listing was not valid XML: {exc}", kind="parse") from exc
        for elem in root.iter():
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "Key" and elem.text and (elem.text.endswith(".grib2.gz") or elem.text.endswith(".grib2")):
                keys.append(elem.text)
        if keys:
            break
    if not keys:
        if last_error:
            raise MrmsUnavailableError(f"MRMS listing failed: {last_error}", kind="network")
        raise MrmsUnavailableError(f"No MRMS {product} files found for {now:%Y-%m-%d}", kind="empty")
    key = sorted(keys)[-1]
    from urllib.parse import quote

    return key, MRMS_BUCKET_URL + "/" + quote(key, safe="/"), _parse_mrms_time(key)


def _decode_grib2_simple(data: bytes) -> tuple[Any, dict[str, Any]] | None:
    """Decode a single-message GRIB2 with DRS template 5.0 (simple packing).

    Returns ``(float32 values, meta)`` or ``None`` when the message uses a
    template that this minimal decoder does not support.
    """
    import struct

    import numpy as np

    if len(data) < 16 or data[:4] != b"GRIB":
        return None
    try:
        total_len = int.from_bytes(data[8:16], "big")
        if total_len <= 0 or total_len > len(data):
            total_len = len(data)
        pos = 16
        nx = ny = 0
        values: Any = None
        meta: dict[str, Any] = {}
        while pos + 5 <= total_len:
            if data[pos:pos + 4] == b"7777":
                break
            sec_len = int.from_bytes(data[pos:pos + 4], "big")
            sec_num = data[pos + 4]
            if sec_len < 5 or pos + sec_len > total_len:
                return None
            body = data[pos + 5:pos + sec_len]
            if sec_num == 3 and len(body) >= 9:
                grid_template = int.from_bytes(body[7:9], "big")
                meta["grid_template"] = grid_template
                if grid_template == 0 and len(body) >= 33:
                    nx = int.from_bytes(body[25:29], "big")
                    ny = int.from_bytes(body[29:33], "big")
                    meta["nx"], meta["ny"] = nx, ny
            elif sec_num == 5 and len(body) >= 15:
                num_points = int.from_bytes(body[0:4], "big")
                drt = int.from_bytes(body[4:6], "big")
                if drt != 0 or num_points <= 0:
                    return None
                ref_raw = body[6:10]
                meta["_ref"] = struct.unpack(">f", ref_raw)[0]
                meta["_bin_scale"] = struct.unpack(">h", body[10:12])[0]
                meta["_dec_scale"] = struct.unpack(">h", body[12:14])[0]
                meta["_bits"] = body[14]
                meta["_num_points"] = num_points
            elif sec_num == 7 and "_ref" in meta:
                bits = int(meta.get("_bits", 0))
                num_points = int(meta.get("_num_points", 0))
                if bits == 0:
                    values = np.full(num_points, float(meta["_ref"]), dtype=np.float32)
                elif bits <= 32:
                    nbytes = (num_points * bits + 7) // 8
                    raw_bytes = body[:nbytes]
                    if num_points <= 0 or len(raw_bytes) < nbytes:
                        return None
                    unpacked = np.zeros(num_points, dtype=np.uint32)
                    bit_pos = 0
                    for i in range(num_points):
                        start = bit_pos >> 3
                        shift = bit_pos & 7
                        take = (shift + bits + 7) >> 3
                        chunk = int.from_bytes(raw_bytes[start:start + take], "big")
                        total_bits = take * 8
                        unpacked[i] = (chunk >> (total_bits - shift - bits)) & ((1 << bits) - 1)
                        bit_pos += bits
                    vals = unpacked.astype(np.float64) * (2.0 ** int(meta["_bin_scale"]))
                    vals = (float(meta["_ref"]) + vals) / (10.0 ** int(meta["_dec_scale"]))
                    values = vals.astype(np.float32)
                meta["_decoded"] = True
            else:
                if sec_num == 7 and "_ref" in meta:
                    return None
            pos += sec_len
        if values is None:
            return None
        if nx and ny and values.size == nx * ny:
            meta["shape"] = (ny, nx)
        return values, meta
    except Exception:
        return None


def decode_mrms_grib2(data: bytes, *, product: str = "reflectivity", key: str = "",
                      decoder: Any = None) -> _MrmsGrid:
    """Decode one MRMS GRIB2 payload.

    An injected ``decoder`` callable (``bytes -> (values, meta)``) is used by
    tests. Installed optional GRIB2 libraries are tried at runtime. Without a
    decoder the call raises ``MrmsUnavailableError`` explicitly - MRMS values
    are never fabricated.
    """
    if isinstance(data, (bytes, bytearray)) and data[:2] == b"\x1f\x8b":
        import gzip

        try:
            data = gzip.decompress(bytes(data))
        except OSError as exc:
            raise MrmsUnavailableError(f"MRMS gzip decode failed: {exc}", kind="decode") from exc
    if decoder is not None:
        try:
            values, meta = decoder(bytes(data))
        except Exception as exc:
            raise MrmsUnavailableError(f"MRMS decoder failed: {exc}", kind="decode") from exc
        units = "dBZ" if product == "reflectivity" else ("in" if product == "mesh" else "s-1")
        return _MrmsGrid(product, key, values, units=units)
    if not mrms_decoder_available():
        raise MrmsUnavailableError(
            "MRMS GRIB2 ingestion needs an optional GRIB2 decoder (cfgrib/eccodes/pygrib); "
            "no decoder is installed, so MRMS layers stay unavailable.",
            kind="decoder_missing",
        )
    import tempfile

    try:
        import cfgrib  # type: ignore

        fd, name = tempfile.mkstemp(suffix=".grib2")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(bytes(data))
            ds = cfgrib.open_dataset(name)  # pragma: no cover - requires optional library
            try:
                var = next(iter(ds.data_vars))
                return _MrmsGrid(product, key, np.asarray(ds[var].values), units=str(ds[var].attrs.get("units", "")))
            finally:
                ds.close()
        finally:
            try:
                os.unlink(name)
            except OSError:
                pass
    except Exception as exc:
        raise MrmsUnavailableError(f"MRMS decoder failed: {exc}", kind="decode") from exc


def fetch_latest_mrms_grid(
    product: str = "reflectivity",
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 10.0,
    decoder: Any = None,
) -> _MrmsGrid:
    """Fetch and decode the newest MRMS grid, or raise ``MrmsUnavailableError``."""
    key, url, _valid = find_latest_mrms_key(product, now=now, session=session, timeout=timeout)
    sess = session or requests
    try:
        resp = sess.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    except Exception as exc:
        raise MrmsUnavailableError(f"MRMS download failed: {exc}", kind="network") from exc
    if getattr(resp, "status_code", 0) != 200:
        raise MrmsUnavailableError(f"MRMS download failed: HTTP {getattr(resp, 'status_code', 0)}", kind="network")
    return decode_mrms_grib2(getattr(resp, "content", b"") or b"", product=product, key=key, decoder=decoder)
