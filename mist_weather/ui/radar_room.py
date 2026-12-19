"""Radar Room: a 2D reflectivity map that says what it is showing.

The replay layer draws the archived KTLX column-maximum reflectivity from the
offline storm pack on a self-contained vector basemap (no third-party tiles),
with the shared time cursor, two-frame comparison, feature inspection and an
explicit blank state for missing slots. A separate "Live location" layer shows
official NWS alert polygons for the selected place; archived alerts are never
drawn as current.
"""
from __future__ import annotations

import math
import os
from datetime import datetime
from typing import Callable, Iterable

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRunnable, QRectF, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..contracts import (
    QUALITY_GATE,
    QUALITY_GRIDDED,
    QUALITY_NONE,
    AlertFeed,
    AppMode,
    DerivedVolume,
    LiveRadarTileFrame,
    OfficialAlert,
    VolumeSample,
)
from ..radar.colormap import dbz_to_rgb, legend_entries
from ..radar.pack import sample_composite
from ..util import format_utc
from .theme import (
    AMBER,
    AMBER_BG,
    AMBER_DIM,
    BLUE,
    BORDER,
    DEEP_NAVY,
    DIM,
    GRAPHITE,
    INK_NAVY,
    MUTED,
    PANEL,
    PANEL_ALT,
    RED,
    TEXT,
    role,
    tone,
)
from .widgets import HLine, Pill, populate_location_combo, select_state_location

# Moore / south Oklahoma City area. Coordinates are approximate town centres,
# used only for the MIST-drawn vector basemap.
STORM_CENTER = (35.3395, -97.4867)
TOWNS = [
    ("Oklahoma City", 35.4676, -97.5164),
    ("Moore", 35.3395, -97.4867),
    ("Norman", 35.2226, -97.4395),
    ("Newcastle", 35.2334, -97.5998),
    ("Tinker AFB", 35.4147, -97.3866),
]

# Simplified road paths (lat, lon), drawn for orientation only.
ROADS = [
    ("I-35", [(35.64, -97.52), (35.52, -97.50), (35.467, -97.47), (35.41, -97.455), (35.34, -97.465),
              (35.27, -97.455), (35.22, -97.445), (35.08, -97.42)], (35.585, -97.508)),
    ("I-40", [(35.46, -97.84), (35.47, -97.66), (35.465, -97.51), (35.46, -97.38), (35.47, -97.18)],
     (35.478, -97.665)),
    ("I-44", [(35.64, -97.72), (35.57, -97.64), (35.50, -97.58), (35.44, -97.55), (35.39, -97.48),
              (35.33, -97.40), (35.27, -97.32)], (35.585, -97.645)),
]
LOCAL_ROADS = [
    [(35.25, -97.65), (35.34, -97.605), (35.46, -97.585), (35.55, -97.52)],
    [(35.20, -97.50), (35.29, -97.40), (35.39, -97.34), (35.49, -97.30)],
    [(35.23, -97.44), (35.225, -97.34), (35.22, -97.22)],
]
WATER_BLOBS = [
    # (lat, lon, rx_km, ry_km, rotation_deg)
    (35.225, -97.225, 4.2, 1.9, -24.0),
    (35.205, -97.265, 2.9, 1.1, -32.0),
    (35.185, -97.30, 1.8, 0.75, -30.0),
]
TERRAIN_BLOBS = [
    (-97.64, 35.45, 12.0, 7.5), (-97.42, 35.31, 10.0, 7.0), (-97.30, 35.22, 9.0, 6.0),
    (-97.56, 35.19, 12.0, 6.0), (-97.50, 35.55, 15.0, 7.0), (-97.34, 35.48, 11.0, 6.0),
]


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def _set_active(widget: QWidget, value: bool) -> None:
    widget.setProperty("active", bool(value))
    _repolish(widget)


def _fmt_coord(lat: float, lon: float) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.4f}°{ns}, {abs(lon):.4f}°{ew}"


def _geometry_points(geometry: dict | None) -> list[tuple[float, float]]:
    """Return (lat, lon) points for GeoJSON Polygon / MultiPolygon geometry."""
    if not isinstance(geometry, dict):
        return []
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not isinstance(coords, list):
        return []
    pts: list[tuple[float, float]] = []
    try:
        if gtype == "Polygon":
            for ring in coords:
                for lon, lat in ((p[0], p[1]) for p in ring):
                    pts.append((float(lat), float(lon)))
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    for lon, lat in ((p[0], p[1]) for p in ring):
                        pts.append((float(lat), float(lon)))
    except (TypeError, ValueError, IndexError):
        return []
    return pts


def geometry_to_path(geometry: dict | None, project: Callable[[float, float], QPointF]) -> QPainterPath:
    """Build a screen-space QPainterPath from GeoJSON Polygon/MultiPolygon.

    ``project`` takes (lat, lon) and returns a QPointF. Unknown or empty geometry
    returns an empty path. Rings are closed; holes use the odd-even fill rule.
    """
    path = QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    if not isinstance(geometry, dict):
        return path
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not isinstance(coords, list):
        return path
    polygons: list = []
    if gtype == "Polygon":
        polygons = [coords]
    elif gtype == "MultiPolygon":
        polygons = coords
    else:
        return path
    for poly in polygons:
        if not isinstance(poly, list):
            continue
        for ring in poly:
            if not isinstance(ring, list) or len(ring) < 3:
                continue
            try:
                first = ring[0]
                path.moveTo(project(float(first[1]), float(first[0])))
                for pos in ring[1:]:
                    path.lineTo(project(float(pos[1]), float(pos[0])))
                path.closeSubpath()
            except (TypeError, ValueError, IndexError):
                continue
    return path


def composite_rgba(vol: DerivedVolume, opacity: float = 1.0, accessible: bool = False) -> np.ndarray:
    """RGBA8 image of the 2D column-maximum composite, north-up.

    Array layout is flipped from the pack's south-to-north rows so row 0 is the
    north edge. Unknown space stays alpha 0. This avoids the 3D-shape assumption
    in the generic colormap helper.
    """
    dbz = np.asarray(vol.composite_dbz, dtype=np.float32)
    quality = np.asarray(vol.composite_quality, dtype=np.uint8)
    rgb = dbz_to_rgb(dbz, accessible=accessible)
    rgba = np.zeros(dbz.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    strength = np.clip((np.nan_to_num(dbz, nan=-30.0) + 5.0) / 18.0, 0.30, 1.0)
    alpha = np.where(
        quality == QUALITY_GATE, 0.94, np.where(quality == QUALITY_GRIDDED, 0.66, 0.0)
    ) * strength * max(0.0, min(1.0, float(opacity)))
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    rgba[quality == QUALITY_NONE, :] = 0
    return np.ascontiguousarray(np.flipud(rgba))


def rgba_to_qimage(rgba: np.ndarray) -> QImage:
    h, w = rgba.shape[:2]
    return QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()


class _TileSignals(QObject):
    done = Signal(str, list)


class _TileFetchWorker(QRunnable):
    """Background loader for dark basemap and live radar tiles."""

    def __init__(self, code: str, jobs: list[dict], cache):
        super().__init__()
        self.code = code
        self.jobs = jobs
        self.cache = cache
        self.signals = _TileSignals()

    def run(self) -> None:
        from ..radar.live_tiles import fetch_basemap_tile_bytes, fetch_radar_tile_bytes

        out: list[tuple] = []
        for job in self.jobs:
            try:
                if job["kind"] == "base":
                    data = fetch_basemap_tile_bytes(int(job["x"]), int(job["y"]), int(job["z"]), cache=self.cache)
                else:
                    data = fetch_radar_tile_bytes(job["frame"], int(job["x"]), int(job["y"]), int(job["z"]), cache=self.cache)
            except Exception:
                data = b""
            if data:
                out.append((job["kind"], job.get("frame_id", ""), int(job["z"]), int(job["x"]), int(job["y"]), data))
        try:
            self.signals.done.emit(self.code, out)
        except RuntimeError:
            pass


class _LiveFrameSignals(QObject):
    ok = Signal(object)
    failed = Signal(str)


class _LiveFramesRunnable(QRunnable):
    def __init__(self):
        super().__init__()
        self.signals = _LiveFrameSignals()

    def run(self) -> None:
        from ..radar.live_tiles import fetch_live_radar_frames

        try:
            frames = fetch_live_radar_frames()
        except Exception as exc:  # noqa: BLE001
            try:
                self.signals.failed.emit(str(exc))
            except RuntimeError:
                pass
        else:
            try:
                if frames:
                    self.signals.ok.emit(frames)
                else:
                    self.signals.failed.emit("live radar frame index unavailable")
            except RuntimeError:
                pass


class RadarMapView(QWidget):
    """Pan/zoom 2D map with live tiles, replay reflectivity, comparison and picking."""

    sampleChanged = Signal(object)   # VolumeSample | None
    liveLocationPicked = Signal(float, float, object)   # lat, lon, alert | None
    liveTilesUpdated = Signal()

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.setMinimumSize(420, 360)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.OpenHandCursor)
        self.setAccessibleName("Radar Room map")
        self.setAccessibleDescription(
            "Pan with drag, zoom with the mouse wheel, double-click to reset. "
            "Click the reflectivity layer to inspect a value."
        )
        self.layer_mode = "replay"           # replay | live (alerts only) | live_radar
        self.opacity = 1.0
        self.compare = False
        self.frame_b = ""
        self.split_fraction = 0.5
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.selected: tuple[float, float] | None = None
        self.last_sample: VolumeSample | None = None
        self._press_pos: QPointF | None = None
        self._last_pos: QPointF | None = None
        self._dragged = False
        self._split_drag = False
        self._image_cache: dict[tuple, QImage] = {}
        self._place_key: tuple | None = None
        # Live radar tile state.
        self.live_frames: list[LiveRadarTileFrame] = []
        self.live_frame_index = 0
        self.live_status = ""
        self.live_error = ""
        self.show_reflectivity = True
        self.show_alerts = True
        self.show_locations = True
        self.show_radar_sites = True
        self.show_labels = True
        self.show_range_rings = True
        self.current_alert: OfficialAlert | None = None
        self.last_live_pick: tuple[float, float, OfficialAlert | None] | None = None
        self._tile_images: dict[tuple, QImage] = {}
        self._tile_jobs: set[tuple] = set()
        self._tile_workers: dict[str, _TileFetchWorker] = {}
        self._tile_generation = 0
        self._tile_image_limit = 96
        self._auto_fetch_tiles = os.environ.get("MIST_DISABLE_LIVE_TILES", "").strip().lower() not in {"1", "true", "yes"}
        self._tile_timer = QTimer(self)
        self._tile_timer.setSingleShot(True)
        self._tile_timer.setInterval(160)
        self._tile_timer.timeout.connect(self._start_tile_fetch)

    # ---- view controls ------------------------------------------------
    def set_opacity(self, value: float) -> None:
        value = max(0.0, min(1.0, float(value)))
        if abs(value - self.opacity) > 1e-4:
            self.opacity = value
            self.update()

    def set_compare(self, enabled: bool, frame_b: str | None = None) -> None:
        self.compare = bool(enabled)
        if frame_b is not None:
            self.frame_b = frame_b
        self.update()

    def set_layer_mode(self, mode: str) -> None:
        if mode not in {"replay", "live", "live_radar"}:
            return
        if mode != self.layer_mode:
            self._invalidate_tile_fetch(clear_images=True)
        self.layer_mode = mode
        self.compare = False if mode != "replay" else self.compare
        self.selected = None
        self.last_sample = None
        self.last_live_pick = None
        self.current_alert = None
        self.frame_b = ""
        if mode == "live_radar":
            self.live_frames = []
            self.live_frame_index = 0
            self.live_error = ""
        self.reset_view()
        if mode == "live_radar" and self._auto_fetch_tiles:
            self._tile_timer.start()

    # ---- live radar layer controls -----------------------------------
    def set_live_frames(self, frames: list[LiveRadarTileFrame], index: int | None = None) -> None:
        self.live_frames = list(frames or [])
        if index is None:
            past = [i for i, f in enumerate(self.live_frames) if not f.is_forecast]
            index = past[-1] if past else (len(self.live_frames) - 1 if self.live_frames else 0)
        self.live_frame_index = max(0, min(len(self.live_frames) - 1, int(index))) if self.live_frames else 0
        self.live_error = ""
        self._invalidate_tile_fetch(clear_images=True)
        if self.layer_mode == "live_radar" and self._auto_fetch_tiles:
            self._tile_timer.start()
        self.update()

    def set_live_frame_index(self, index: int) -> None:
        if not self.live_frames:
            self.live_frame_index = 0
            return
        idx = max(0, min(len(self.live_frames) - 1, int(index)))
        if idx != self.live_frame_index:
            self.live_frame_index = idx
            self.update()

    def current_live_frame(self) -> LiveRadarTileFrame | None:
        if 0 <= self.live_frame_index < len(self.live_frames):
            return self.live_frames[self.live_frame_index]
        return None

    def set_live_status(self, text: str, *, error: bool = False) -> None:
        if error:
            self.live_error = text
        else:
            self.live_error = ""
        self.live_status = text
        self.update()

    def set_layer_visibility(self, name: str, visible: bool) -> None:
        if hasattr(self, name):
            setattr(self, name, bool(visible))
            self.update()

    def _show_title_text(self) -> bool:
        title = os.environ.get("MIST_MAP_TILE_HOST", "")
        return bool(title)

    def _tile_zoom(self) -> tuple[int, float]:
        clat, _ = self._center_lat_lon()
        ppk = self.px_per_km()
        coslat = max(0.15, math.cos(math.radians(clat)))
        # Web-Mercator pixels per km near the map centre.
        raw = ppk * 360.0 * 111.32 * coslat / 256.0
        z = int(math.floor(math.log2(max(1e-6, raw))))
        z = max(3, min(15, z))
        merc_ppk = (256.0 * (2 ** z)) / (360.0 * 111.32 * coslat)
        factor = ppk / max(1e-9, merc_ppk)
        return z, factor

    def _tile_screen_rect(self, tx: int, ty: int, z: int, cxw: float, cyw: float, factor: float) -> QRectF:
        x0 = self.width() / 2.0 + self.pan_x + (tx * 256.0 - cxw) * factor
        y0 = self.height() / 2.0 + self.pan_y + (ty * 256.0 - cyw) * factor
        size = 256.0 * factor
        return QRectF(x0, y0, size + 0.5, size + 0.5)

    def _visible_live_tiles(self) -> tuple[int, float, float, float, list[tuple[int, int]]]:
        from ..radar.live_tiles import latlon_to_world_px

        clat, clon = self._center_lat_lon()
        z, factor = self._tile_zoom()
        cxw, cyw = latlon_to_world_px(clat, clon, z)
        n = 2 ** z
        w, h = self.width(), self.height()
        tiles: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for sx, sy in ((0, 0), (w, 0), (0, h), (w, h), (w / 2, h / 2)):
            wx = cxw + (sx - w / 2.0 - self.pan_x) / max(1e-9, factor)
            wy = cyw + (sy - h / 2.0 - self.pan_y) / max(1e-9, factor)
            tx = max(0, min(n - 1, int(wx // 256.0)))
            ty = max(0, min(n - 1, int(wy // 256.0)))
            if (tx, ty) not in seen:
                seen.add((tx, ty))
                tiles.append((tx, ty))
        return z, factor, cxw, cyw, tiles

    def _invalidate_tile_fetch(self, *, clear_images: bool = False) -> None:
        """Discard in-flight tile work so stale results can never paint."""
        self._tile_generation += 1
        self._tile_jobs.clear()
        self._tile_workers.clear()
        if clear_images:
            self._tile_images.clear()
        try:
            if self._tile_timer.isActive():
                self._tile_timer.stop()
        except Exception:
            pass

    def _remember_tile(self, key: tuple, img: QImage) -> None:
        self._tile_images[key] = img
        limit = max(1, int(getattr(self, "_tile_image_limit", 96)))
        while len(self._tile_images) > limit:
            oldest = next(iter(self._tile_images))
            self._tile_images.pop(oldest, None)

    def _start_tile_fetch(self) -> None:
        if self.layer_mode != "live_radar" or not self._auto_fetch_tiles:
            return
        if self._tile_workers or self.width() < 10 or self.height() < 10:
            return
        gen = self._tile_generation
        z, factor, cxw, cyw, corner_tiles = self._visible_live_tiles()
        if not corner_tiles:
            return
        xs = [t[0] for t in corner_tiles]
        ys = [t[1] for t in corner_tiles]
        n = 2 ** z
        tiles = [(x, y) for x in range(max(0, min(xs)), min(n - 1, max(xs)) + 1)
                 for y in range(max(0, min(ys)), min(n - 1, max(ys)) + 1)]
        frame = self.current_live_frame()
        jobs: list[dict] = []
        for tx, ty in tiles[:12]:
            bkey = ("base", z, tx, ty)
            if bkey not in self._tile_images and bkey not in self._tile_jobs:
                jobs.append({"kind": "base", "z": z, "x": tx, "y": ty})
                self._tile_jobs.add(bkey)
            if self.show_reflectivity and frame is not None and frame.source != "":
                rkey = ("radar", frame.frame_id, z, tx, ty)
                if rkey not in self._tile_images and rkey not in self._tile_jobs:
                    jobs.append({"kind": "radar", "frame": frame, "frame_id": frame.frame_id, "z": z, "x": tx, "y": ty})
                    self._tile_jobs.add(rkey)
        if not jobs:
            return
        import uuid

        code = uuid.uuid4().hex[:8]
        cache = getattr(self.state, "cache", None)
        sent_keys = [
            ("base", z, int(job["x"]), int(job["y"])) if job["kind"] == "base"
            else ("radar", job.get("frame_id", ""), z, int(job["x"]), int(job["y"]))
            for job in jobs
        ]
        worker = _TileFetchWorker(code, jobs, cache)
        self._tile_workers[code] = worker

        def done(c: str, results: list, w=worker, g=gen, keys=sent_keys):
            try:
                self._on_tiles_done(c, results, g, keys)
            except RuntimeError:
                pass

        worker.signals.done.connect(done)
        QThreadPool.globalInstance().start(worker)

    def _on_tiles_done(self, code: str, results: list, gen: int | None = None,
                       sent_keys: list[tuple] | None = None) -> None:
        self._tile_workers.pop(code, None)
        if gen is not None and gen != self._tile_generation:
            return
        if self.layer_mode != "live_radar":
            return
        if sent_keys is None:
            sent_keys = []
            for kind, frame_id, z, x, y, _data in results:
                sent_keys.append(("base", z, x, y) if kind == "base" else (kind, frame_id, z, x, y))
        allowed = set(sent_keys)
        loaded = False
        for kind, frame_id, z, x, y, data in results:
            key = ("base", int(z), int(x), int(y)) if kind == "base" else (kind, frame_id, int(z), int(x), int(y))
            if key not in allowed:
                continue
            img = QImage()
            if img.loadFromData(data):
                self._remember_tile(key, img)
                loaded = True
        # Clear only this worker's requested jobs. Failed/missing tiles become
        # retryable; keys from a newer request are never touched.
        for key in sent_keys:
            self._tile_jobs.discard(key)
        if loaded:
            self.update()
            self.liveTilesUpdated.emit()


    def reset_view(self) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.split_fraction = 0.5
        self.update()

    # ---- projection ---------------------------------------------------
    def _grid(self) -> dict:
        return self.state.pack.grid

    def _storm_center(self) -> tuple[float, float]:
        g = self._grid()
        return ((g["lat_min"] + g["lat_max"]) / 2.0, (g["lon_min"] + g["lon_max"]) / 2.0)

    def _place(self) -> tuple[float, float, str]:
        place = self.state.place
        return (float(place.lat), float(place.lon), place.label)

    def _alert_bounds(self) -> tuple[float, float, float, float] | None:
        feed = self.state.alerts
        if feed is None:
            return None
        pts: list[tuple[float, float]] = []
        for alert in feed.current_alerts():
            pts.extend(_geometry_points(alert.geometry))
        if not pts:
            return None
        lats = [p[0] for p in pts]
        lons = [p[1] for p in pts]
        return min(lats), max(lats), min(lons), max(lons)

    def _center_lat_lon(self) -> tuple[float, float]:
        if self.layer_mode in {"live", "live_radar"}:
            lat, lon, _ = self._place()
            return lat, lon
        return self._storm_center()

    def _base_px_per_km(self) -> float:
        w, h = max(1, self.width()), max(1, self.height())
        clat, clon = self._center_lat_lon()
        if self.layer_mode == "live_radar":
            lat_km = 300.0
            lon_km = 300.0
        elif self.layer_mode == "live":
            bounds = self._alert_bounds()
            if bounds is not None:
                lat0, lat1, lon0, lon1 = bounds
                lat_mid = (lat0 + lat1) / 2.0
                lat_span = max(0.12, (lat1 - lat0) * 1.35)
                lon_span = max(0.12, (lon1 - lon0) * 1.35)
                lat_km = lat_span * 111.32
                lon_km = lon_span * 111.32 * max(0.3, math.cos(math.radians(lat_mid)))
            else:
                lat_km = 0.9 * 111.32
                lon_km = 1.1 * 111.32 * max(0.3, math.cos(math.radians(clat)))
        else:
            g = self._grid()
            lat_km = (g["lat_max"] - g["lat_min"]) * 111.32 * 1.10
            lon_km = (g["lon_max"] - g["lon_min"]) * 111.32 * math.cos(math.radians(clat)) * 1.10
        return max(0.5, min((w - 90.0) / max(1.0, lon_km), (h - 112.0) / max(1.0, lat_km)))

    def px_per_km(self) -> float:
        return self._base_px_per_km() * self.zoom

    def _km_per_lon_deg(self) -> float:
        clat, _ = self._center_lat_lon()
        return 111.32 * max(0.2, math.cos(math.radians(clat)))

    def latlon_to_screen(self, lat: float, lon: float) -> QPointF:
        clat, clon = self._center_lat_lon()
        ppk = self.px_per_km()
        x = self.width() / 2.0 + self.pan_x + (float(lon) - clon) * self._km_per_lon_deg() * ppk
        y = self.height() / 2.0 + self.pan_y - (float(lat) - clat) * 111.32 * ppk
        return QPointF(x, y)

    def screen_to_latlon(self, x: float, y: float) -> tuple[float, float]:
        clat, clon = self._center_lat_lon()
        ppk = max(1e-6, self.px_per_km())
        lon = clon + (float(x) - self.width() / 2.0 - self.pan_x) / (self._km_per_lon_deg() * ppk)
        lat = clat - (float(y) - self.height() / 2.0 - self.pan_y) / (111.32 * ppk)
        return lat, lon

    # ---- state helpers ------------------------------------------------
    def _cursor_ref(self):
        return self.state.cursor.current()

    def is_blank(self) -> bool:
        """True when the replay has no present frame to display."""
        if self.layer_mode != "replay":
            return False
        ref = self._cursor_ref()
        return ref is None or bool(ref.missing)

    def missing_message(self) -> str:
        if self.layer_mode != "replay":
            return ""
        ref = self._cursor_ref()
        if ref is None:
            return "No replay frame is selected."
        if not ref.missing:
            return ""
        reason = ref.reason or "This scan is not part of the offline pack."
        return (
            f"FRAME MISSING — no observation displayed\n{ref.label} · {ref.source_id}\n{reason}\n"
            "No smoothed or repeated frame is substituted. Unknown space is not clear air."
        )

    def _frame_by_id(self, frame_id: str):
        for i, ref in enumerate(self.state.cursor.frames):
            if ref.frame_id == frame_id:
                return i, ref
        return -1, None

    def compare_frame(self):
        if not self.frame_b:
            return None, None
        idx, ref = self._frame_by_id(self.frame_b)
        if ref is None:
            return None, None
        if ref.missing:
            return idx, ref
        return idx, ref

    def compare_labels(self) -> tuple[str, str]:
        cur = self._cursor_ref()
        a = f"A · {cur.label if cur else 'no frame'} · shared cursor"
        _, ref_b = self.compare_frame()
        if ref_b is None:
            return a, "B · not selected"
        b = f"B · {ref_b.label} · differs from cursor time" if (cur is None or ref_b.frame_id != cur.frame_id) \
            else f"B · {ref_b.label} · same as cursor"
        return a, b

    def _image_for(self, vol: DerivedVolume, accessible: bool) -> QImage:
        key = (vol.frame_id, int(round(self.opacity * 100)), bool(accessible), getattr(vol, "dbz", None) is not None)
        img = self._image_cache.get(key)
        if img is None:
            img = rgba_to_qimage(composite_rgba(vol, self.opacity, accessible))
            if len(self._image_cache) > 18:
                self._image_cache.clear()
            self._image_cache[key] = img
        return img

    # ---- picking ------------------------------------------------------
    def clear_selection(self) -> None:
        self.selected = None
        self.last_sample = None
        self.update()

    def sample_at_screen(self, x: float, y: float) -> VolumeSample | None:
        """Pick the visible composite at screen x/y; returns None when unavailable."""
        if self.layer_mode != "replay":
            return None
        ref = self._cursor_ref()
        if ref is None or ref.missing:
            self.clear_selection()
            return None
        idx_a = self.state.cursor.index
        vol = self.state.frame_volume(idx_a)
        if vol is None:
            self.clear_selection()
            return None
        if self.compare and x > self.split_fraction * self.width():
            idx_b, ref_b = self.compare_frame()
            if ref_b is not None and not ref_b.missing:
                vol_b = self.state.frame_volume(idx_b)
                if vol_b is not None:
                    vol = vol_b
        lat, lon = self.screen_to_latlon(x, y)
        sample = sample_composite(vol, lat, lon)
        self.selected = (float(lat), float(lon))
        self.last_sample = sample
        self.sampleChanged.emit(sample)
        self.update()
        return sample

    # ---- mouse / keyboard --------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            pos = event.position()
            self._press_pos = pos
            self._last_pos = pos
            self._dragged = False
            self._split_drag = bool(
                self.layer_mode == "replay" and self.compare and not self.is_blank()
                and abs(pos.x() - self.split_fraction * self.width()) <= 9.0
            )
            self.setCursor(Qt.SizeHorCursor if self._split_drag else Qt.ClosedHandCursor)
            self.setFocus(Qt.MouseFocusReason)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self.layer_mode == "replay" and self.compare and not self.is_blank() and self._press_pos is None:
            near = abs(pos.x() - self.split_fraction * self.width()) <= 9.0
            self.setCursor(Qt.SizeHorCursor if near else Qt.OpenHandCursor)
        if self._press_pos is None or not (event.buttons() & Qt.LeftButton):
            return
        if self._split_drag:
            self.split_fraction = max(0.05, min(0.95, pos.x() / max(1.0, self.width())))
            self._dragged = True
            self.update()
            event.accept()
            return
        if self._last_pos is not None:
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            if abs(pos.x() - self._press_pos.x()) + abs(pos.y() - self._press_pos.y()) > 4.0:
                self._dragged = True
            if self._dragged:
                self.pan_x += dx
                self.pan_y += dy
                self.update()
        self._last_pos = pos
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._press_pos is not None:
            pos = event.position()
            if self._split_drag:
                self._dragged = True
            if not self._dragged:
                if self.layer_mode == "live_radar":
                    lat, lon = self.screen_to_latlon(pos.x(), pos.y())
                    alert = None
                    feed = self.state.alerts
                    if self.show_alerts and feed is not None:
                        try:
                            from ..radar.live_tiles import find_alert_at

                            alert = find_alert_at(feed, lat, lon)
                        except Exception:
                            alert = None
                    self.selected = (float(lat), float(lon))
                    self.current_alert = alert
                    self.last_live_pick = (float(lat), float(lon), alert)
                    self.liveLocationPicked.emit(float(lat), float(lon), alert)
                    self.update()
                else:
                    sample = self.sample_at_screen(pos.x(), pos.y())
                    if sample is None and self.layer_mode == "replay":
                        self.sampleChanged.emit(None)
            elif self.layer_mode == "live_radar" and self._auto_fetch_tiles:
                self._tile_timer.start()
            self._press_pos = None
            self._last_pos = None
            self._dragged = False
            self._split_drag = False
            self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if not delta:
            return
        pos = event.position()
        before = self.screen_to_latlon(pos.x(), pos.y())
        new_zoom = max(0.6, min(8.0, self.zoom * math.exp(delta / 650.0)))
        if abs(new_zoom - self.zoom) < 1e-4:
            return
        self.zoom = new_zoom
        clat, clon = self._center_lat_lon()
        ppk = self.px_per_km()
        self.pan_x = pos.x() - self.width() / 2.0 - (before[1] - clon) * self._km_per_lon_deg() * ppk
        self.pan_y = pos.y() - self.height() / 2.0 + (before[0] - clat) * 111.32 * ppk
        if self.layer_mode == "live_radar" and self._auto_fetch_tiles:
            self._tile_timer.start()
        self.update()
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Left:
            self.state.step_cursor(-1, include_missing=True)
            event.accept()
            return
        if event.key() == Qt.Key_Right:
            self.state.step_cursor(1, include_missing=True)
            event.accept()
            return
        if event.key() == Qt.Key_Space:
            self.state.toggle_play()
            event.accept()
            return
        super().keyPressEvent(event)

    # ---- painting: basemap -------------------------------------------
    def _draw_terrain(self, p: QPainter, ppk: float) -> None:
        p.setPen(Qt.NoPen)
        for lon, lat, rx, ry in TERRAIN_BLOBS:
            c = self.latlon_to_screen(lat, lon)
            p.setBrush(QColor(24, 44, 54, 72))
            p.drawEllipse(c, rx * ppk, ry * ppk)
            p.setBrush(QColor(16, 34, 44, 70))
            p.drawEllipse(QPointF(c.x() + rx * ppk * 0.25, c.y() - ry * ppk * 0.2), rx * ppk * 0.55, ry * ppk * 0.55)

    def _draw_grid(self, p: QPainter, lat0: float, lat1: float, lon0: float, lon1: float, step: float = 0.05) -> None:
        w, h = self.width(), self.height()
        minor = QPen(QColor(57, 82, 104, 38), 1.0)
        major = QPen(QColor(74, 102, 126, 66), 1.0)
        small = QFont("DejaVu Sans", 7)
        p.setFont(small)

        def frange(a: float, b: float, s: float) -> list[float]:
            out = []
            n = int(math.floor(a / s))
            while n * s <= b + 1e-9:
                out.append(n * s)
                n += 1
            return out

        for lat in frange(lat0, lat1, step):
            pt_a = self.latlon_to_screen(lat, lon0)
            pt_b = self.latlon_to_screen(lat, lon1)
            y = pt_a.y()
            if -20 <= y <= h + 20:
                is_major = abs((lat * 10.0) - round(lat * 10.0)) < 1e-6
                p.setPen(major if is_major else minor)
                p.drawLine(QPointF(0, y), QPointF(w, y))
                if is_major and y > 64:
                    p.setPen(QColor(MUTED))
                    p.drawText(QRectF(6, y - 7, 52, 14), Qt.AlignLeft | Qt.AlignVCenter, f"{lat:.1f}°N")
        for lon in frange(lon0, lon1, step):
            pt_a = self.latlon_to_screen(lat0, lon)
            pt_b = self.latlon_to_screen(lat1, lon)
            x = pt_a.x()
            if -20 <= x <= w + 20:
                is_major = abs((lon * 10.0) - round(lon * 10.0)) < 1e-6
                p.setPen(major if is_major else minor)
                p.drawLine(QPointF(x, 0), QPointF(x, h))
                if is_major:
                    p.setPen(QColor(MUTED))
                    p.drawText(QRectF(x - 34, h - 20, 68, 14), Qt.AlignHCenter | Qt.AlignVCenter, f"{abs(lon):.1f}°W")

    def _draw_water(self, p: QPainter, ppk: float) -> None:
        # A small river winding past Newcastle and Moore.
        river = QPainterPath()
        pts = [(35.19, -97.64), (35.24, -97.61), (35.30, -97.585), (35.36, -97.56), (35.43, -97.535),
               (35.50, -97.50), (35.57, -97.44)]
        for i, (lat, lon) in enumerate(pts):
            q = self.latlon_to_screen(lat, lon)
            if i == 0:
                river.moveTo(q)
            else:
                river.lineTo(q)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(34, 82, 112), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(river)
        # Lake Thunderbird: stylised blobs, not a survey shoreline.
        p.setPen(QPen(QColor(60, 110, 142), 1.0))
        for lat, lon, rx, ry, rot in WATER_BLOBS:
            c = self.latlon_to_screen(lat, lon)
            p.save()
            p.translate(c)
            p.rotate(rot)
            p.setBrush(QColor("#133b57"))
            p.drawEllipse(QPointF(0, 0), rx * ppk, ry * ppk)
            p.restore()

    def _draw_roads(self, p: QPainter, ppk: float) -> None:
        small = QFont("DejaVu Sans", 7)
        small.setBold(True)
        p.setFont(small)
        for pts in LOCAL_ROADS:
            path = QPainterPath()
            for i, (lat, lon) in enumerate(pts):
                q = self.latlon_to_screen(lat, lon)
                if i == 0:
                    path.moveTo(q)
                else:
                    path.lineTo(q)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(76, 94, 112, 105), 1.2))
            p.drawPath(path)
        for name, pts, label_pos in ROADS:
            path = QPainterPath()
            for i, (lat, lon) in enumerate(pts):
                q = self.latlon_to_screen(lat, lon)
                if i == 0:
                    path.moveTo(q)
                else:
                    path.lineTo(q)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(12, 20, 30, 220), 4.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)
            p.setPen(QPen(QColor(150, 130, 92), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)
            lq = self.latlon_to_screen(label_pos[0], label_pos[1])
            if 58 <= lq.x() <= self.width() - 10 and 58 <= lq.y() <= self.height() - 30:
                rect = QRectF(lq.x() - 15, lq.y() - 8, 30, 14)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(12, 22, 34, 225))
                p.drawRoundedRect(rect, 4, 4)
                p.setPen(QColor("#d9c38e"))
                p.drawText(rect, Qt.AlignCenter, name)

    def _draw_towns(self, p: QPainter) -> None:
        font = QFont("DejaVu Sans", 8)
        font.setBold(True)
        p.setFont(font)
        for name, lat, lon in TOWNS:
            q = self.latlon_to_screen(lat, lon)
            if not (-30 <= q.x() <= self.width() + 30 and -30 <= q.y() <= self.height() + 30):
                continue
            is_moore = name == "Moore"
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(AMBER if is_moore else "#c7d5e3"))
            p.drawEllipse(q, 2.8, 2.8)
            label_rect = QRectF(q.x() - 60, q.y() + 6, 120, 16) if not is_moore else QRectF(q.x() - 60, q.y() - 44, 120, 16)
            for dx, dy, col in ((1, 1, QColor(4, 10, 18, 230)), (0, 0, QColor(AMBER if is_moore else "#d7e3ee"))):
                p.setPen(col)
                p.drawText(label_rect.translated(dx, dy), Qt.AlignHCenter | Qt.AlignVCenter, name)

    def _draw_pin(self, p: QPainter, lat: float, lon: float, label: str, color: str = AMBER) -> None:
        q = self.latlon_to_screen(lat, lon)
        # Pin teardrop: circle above the point, small triangle to the point.
        head = QPointF(q.x(), q.y() - 17)
        p.setPen(QPen(QColor(6, 14, 24, 235), 3.5))
        p.drawLine(head, q)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(head, 7.2, 7.2)
        p.setBrush(QColor(INK_NAVY))
        p.drawEllipse(head, 2.6, 2.6)
        f = QFont("DejaVu Sans", 9)
        f.setBold(True)
        p.setFont(f)
        rect = QRectF(q.x() - 90, q.y() + 6, 180, 18)
        p.setPen(QColor(4, 10, 18, 235))
        p.drawText(rect.translated(1, 1), Qt.AlignHCenter | Qt.AlignVCenter, label)
        p.setPen(QColor(color))
        p.drawText(rect, Qt.AlignHCenter | Qt.AlignVCenter, label)

    def _draw_basemap(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor("#0a1724"))
        bg.setColorAt(1.0, QColor("#08121d"))
        p.fillRect(self.rect(), QBrush(bg))
        ppk = self.px_per_km()
        if self.layer_mode == "replay":
            g = self._grid()
            self._draw_terrain(p, ppk)
            self._draw_grid(p, g["lat_min"] - 0.10, g["lat_max"] + 0.10, g["lon_min"] - 0.10, g["lon_max"] + 0.10, 0.05)
            self._draw_water(p, ppk)
            self._draw_roads(p, ppk)
        else:
            lat, lon, _ = self._place()
            self._draw_grid(p, lat - 1.0, lat + 1.0, lon - 1.2, lon + 1.2, 0.1)

    # ---- painting: radar and overlays --------------------------------
    def _draw_radar(self, p: QPainter, vol: DerivedVolume, clip: QRectF | None) -> None:
        g = self._grid()
        top_left = self.latlon_to_screen(g["lat_max"], g["lon_min"])
        bottom_right = self.latlon_to_screen(g["lat_min"], g["lon_max"])
        target = QRectF(top_left, bottom_right).normalized()
        img = self._image_for(vol, bool(getattr(self.state, "accessible_palette", False)))
        p.save()
        if clip is not None:
            p.setClipRect(clip)
        else:
            p.setClipRect(QRectF(0, 0, self.width(), self.height()))
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.drawImage(target, img)
        p.restore()

    def _draw_compare_chrome(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        x = self.split_fraction * w
        p.setPen(QPen(QColor(4, 10, 18, 230), 5.0))
        p.drawLine(QPointF(x, 0), QPointF(x, h))
        p.setPen(QPen(QColor(AMBER), 2.0))
        p.drawLine(QPointF(x, 0), QPointF(x, h))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(AMBER))
        p.drawRoundedRect(QRectF(x - 13, h / 2 - 22, 26, 44), 7, 7)
        p.setPen(QColor("#1b1407"))
        f = QFont("DejaVu Sans", 8)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(x - 13, h / 2 - 22, 26, 44), Qt.AlignCenter, "A\nB")
        label_a, label_b = self.compare_labels()
        self._label_box(p, 14, 52, label_a, AMBER)
        self._label_box(p, w - 14, 52, label_b, "#a8d5ff", align_right=True)

    def _label_box(self, p: QPainter, x: float, y: float, text: str, color: str, *, align_right: bool = False) -> None:
        f = QFont("DejaVu Sans", 8)
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        width = min(self.width() - 28, fm.horizontalAdvance(text) + 20)
        rect = QRectF(x - width if align_right else x, y, width, 24)
        p.setPen(QPen(QColor(color), 1.0))
        p.setBrush(QColor(8, 17, 28, 235))
        p.drawRoundedRect(rect, 7, 7)
        p.setPen(QColor(color))
        p.drawText(rect, Qt.AlignCenter, text)

    def _draw_missing(self, p: QPainter, ref) -> None:
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(6, 12, 20, 150))
        # Strip the stale comparison chrome: no observation is shown for this slot.
        box_w = min(560.0, max(300.0, w - 70.0))
        box_h = 156.0
        box = QRectF((w - box_w) / 2.0, (h - box_h) / 2.0 + 6.0, box_w, box_h)
        p.setPen(QPen(QColor("#8a5057"), 1.2, Qt.DashLine))
        p.setBrush(QColor(20, 18, 24, 242))
        p.drawRoundedRect(box, 12, 12)
        f = QFont("DejaVu Sans", 10)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("#ffb3b3"))
        p.drawText(QRectF(box.left() + 18, box.top() + 16, box.width() - 36, 24),
                   Qt.AlignHCenter | Qt.AlignVCenter, "FRAME MISSING — no observation displayed")
        f2 = QFont("DejaVu Sans", 9)
        f2.setBold(True)
        p.setFont(f2)
        p.setPen(QColor(AMBER))
        p.drawText(QRectF(box.left() + 18, box.top() + 44, box.width() - 36, 20),
                   Qt.AlignHCenter | Qt.AlignVCenter, f"{ref.label}  ·  {ref.source_id or ref.frame_id}")
        f3 = QFont("DejaVu Sans", 8)
        p.setFont(f3)
        p.setPen(QColor("#c6d5e4"))
        reason = ref.reason or "This scan is not included in the offline pack. MIST does not fill the slot."
        p.drawText(QRectF(box.left() + 20, box.top() + 70, box.width() - 40, 64),
                   Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, reason)
        p.setPen(QColor(MUTED))
        f4 = QFont("DejaVu Sans", 7)
        p.setFont(f4)
        p.drawText(QRectF(box.left() + 18, box.bottom() - 22, box.width() - 36, 14),
                   Qt.AlignHCenter | Qt.AlignVCenter,
                   "No smoothed or repeated frame is substituted. Unknown space is not clear air.")

    def _draw_selected(self, p: QPainter) -> None:
        if self.selected is None:
            return
        q = self.latlon_to_screen(*self.selected)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(4, 10, 18, 235), 4.5))
        p.drawEllipse(q, 8.0, 8.0)
        p.setPen(QPen(QColor(TEXT), 2.0))
        p.drawEllipse(q, 8.0, 8.0)
        p.drawLine(QPointF(q.x() - 13, q.y()), QPointF(q.x() + 13, q.y()))
        p.drawLine(QPointF(q.x(), q.y() - 13), QPointF(q.x(), q.y() + 13))

    def _draw_alerts(self, p: QPainter) -> None:
        feed = self.state.alerts
        if feed is None:
            return
        for alert in feed.current_alerts():
            path = geometry_to_path(alert.geometry, self.latlon_to_screen)
            if path.isEmpty():
                continue
            alpha = int(round(56.0 * max(0.0, min(1.0, self.opacity))))
            p.setBrush(QColor(255, 92, 92, alpha))
            pen_col = QColor("#ff9b9b")
            pen_col.setAlpha(int(round(255.0 * max(0.15, min(1.0, self.opacity)))))
            p.setPen(QPen(pen_col, 1.8))
            p.drawPath(path)

    def _draw_tile_image(self, p: QPainter, img: QImage, rect: QRectF, opacity: float = 1.0) -> None:
        if img.isNull() or opacity <= 0.0:
            return
        p.save()
        if opacity < 0.999:
            p.setOpacity(opacity)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.drawImage(rect, img)
        p.restore()

    def _draw_live_tiles(self, p: QPainter, *, kind: str = "base") -> bool:
        """Draw cached vector-tile images for the current view. No network in paint."""
        z, factor, cxw, cyw, corner_tiles = self._visible_live_tiles()
        if not corner_tiles:
            return False
        xs = [t[0] for t in corner_tiles]
        ys = [t[1] for t in corner_tiles]
        n = 2 ** z
        frame = self.current_live_frame()
        frame_id = frame.frame_id if frame is not None else ""
        any_drawn = False
        for tx in range(max(0, min(xs)), min(n - 1, max(xs)) + 1):
            for ty in range(max(0, min(ys)), min(n - 1, max(ys)) + 1):
                key = ("base", z, tx, ty) if kind == "base" else ("radar", frame_id, z, tx, ty)
                img = self._tile_images.get(key)
                if img is None:
                    continue
                rect = self._tile_screen_rect(tx, ty, z, cxw, cyw, factor)
                self._draw_tile_image(p, img, rect, 1.0 if kind == "base" else max(0.0, min(1.0, self.opacity)))
                any_drawn = True
        return any_drawn

    def _draw_live_warning(self, p: QPainter, text: str) -> None:
        w, h = self.width(), self.height()
        f = QFont("DejaVu Sans", 9)
        f.setBold(True)
        p.setFont(f)
        fm = p.fontMetrics()
        box_w = min(w - 60.0, max(320.0, fm.horizontalAdvance(text) + 36.0))
        box = QRectF((w - box_w) / 2.0, h - 96.0, box_w, 38.0)
        p.setPen(QPen(QColor("#8a5057"), 1.2))
        p.setBrush(QColor(24, 18, 22, 235))
        p.drawRoundedRect(box, 9, 9)
        p.setPen(QColor("#ffd0d0"))
        p.drawText(box, Qt.AlignCenter | Qt.TextWordWrap, text)

    def _paint_live_radar(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor("#091521"))
        bg.setColorAt(1.0, QColor("#070f19"))
        p.fillRect(self.rect(), QBrush(bg))
        drew_base = self._draw_live_tiles(p, kind="base")
        clat, clon = self._center_lat_lon()
        if not drew_base:
            ppk = self.px_per_km()
            lat_span = max(0.2, (h / 2.0 + 20.0) / (111.32 * max(1.0, ppk)))
            lon_span = max(0.2, (w / 2.0 + 40.0) / (111.32 * max(1.0, abs(math.cos(math.radians(clat)))) * max(1.0, ppk)))
            self._draw_grid(p, clat - lat_span, clat + lat_span, clon - lon_span, clon + lon_span,
                            0.1 if lat_span < 1.2 else 0.25)

        frame = self.current_live_frame()
        drew_radar = False
        if self.show_reflectivity and frame is not None:
            drew_radar = self._draw_live_tiles(p, kind="radar")
        if self.show_reflectivity and frame is None:
            pass  # explicit live warning is drawn below; never show a fake frame
        elif self.show_reflectivity and not drew_radar and frame is not None and self._tile_jobs:
            # Tiles are still loading: label it as loading, not clear air.
            f = QFont("DejaVu Sans", 8)
            p.setFont(f)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(16, h - 58, w - 32, 18), Qt.AlignLeft | Qt.AlignVCenter, "Loading live radar tiles…")

        # Radar range rings around the active location.
        ppk = self.px_per_km()
        if self.show_range_rings:
            c = self.latlon_to_screen(clat, clon)
            p.setBrush(Qt.NoBrush)
            for ring_km in (25, 50, 100, 150):
                radius = ring_km * ppk
                if 18 <= radius <= max(w, h) * 1.3:
                    pen = QPen(QColor(150, 185, 215, 58), 1.0, Qt.DashLine)
                    p.setPen(pen)
                    p.drawEllipse(c, radius, radius)
                    if self.show_labels:
                        p.setPen(QColor(150, 175, 198, 160))
                        f = QFont("DejaVu Sans", 7)
                        p.setFont(f)
                        p.drawText(QPointF(c.x() + 4, c.y() - radius - 3), f"{ring_km} km")

        # Official NWS alert polygons, colour-coded by severity.
        feed = self.state.alerts
        if self.show_alerts and feed is not None:
            from ..radar.live_tiles import alert_severity_color

            for alert in feed.current_alerts():
                path = geometry_to_path(alert.geometry, self.latlon_to_screen)
                if path.isEmpty():
                    continue
                color = QColor(alert_severity_color(alert))
                fill = QColor(color)
                fill.setAlpha(58 if alert is not self.current_alert else 92)
                p.setBrush(fill)
                pen = QPen(color, 2.6 if alert is self.current_alert else 1.7)
                p.setPen(pen)
                p.drawPath(path)

        # Saved locations and nearest radar sites.
        if self.show_locations:
            for loc in (getattr(self.state, "saved_locations", None) or []):
                llat, llon = float(getattr(loc, "lat", 0.0)), float(getattr(loc, "lon", 0.0))
                if getattr(loc, "is_sample", False):
                    continue
                q = self.latlon_to_screen(llat, llon)
                if not (-40 <= q.x() <= w + 40 and -40 <= q.y() <= h + 40):
                    continue
                p.setPen(QPen(QColor("#07101a"), 2.0))
                p.setBrush(QColor("#7cc8ff"))
                p.drawEllipse(q, 4.0, 4.0)
                if self.show_labels:
                    label = getattr(loc, "label", None) or getattr(loc, "name", "")
                    f = QFont("DejaVu Sans", 8)
                    p.setFont(f)
                    p.setPen(QColor(4, 10, 18, 230))
                    p.drawText(QRectF(q.x() - 70 + 1, q.y() + 7 + 1, 140, 15), Qt.AlignHCenter, str(label))
                    p.setPen(QColor("#b9dcf5"))
                    p.drawText(QRectF(q.x() - 70, q.y() + 7, 140, 15), Qt.AlignHCenter, str(label))

        sites = getattr(self.state, "radar_sites", None)
        if not sites:
            try:
                from ..providers.places import nearest_radar_sites

                place = getattr(self.state, "place", None)
                if place is not None:
                    sites = nearest_radar_sites(place.lat, place.lon, limit=3)
            except Exception:
                sites = []
        if self.show_radar_sites and sites:
            for site in sites:
                slat, slon = float(site.lat), float(site.lon)
                q = self.latlon_to_screen(slat, slon)
                if not (-50 <= q.x() <= w + 50 and -50 <= q.y() <= h + 50):
                    continue
                p.save()
                p.translate(q)
                p.rotate(45)
                p.setPen(QPen(QColor("#07101a"), 2.0))
                p.setBrush(QColor("#ffd166"))
                p.drawRect(QRectF(-5.0, -5.0, 10.0, 10.0))
                p.restore()
                if self.show_labels:
                    f = QFont("DejaVu Sans", 8)
                    f.setBold(True)
                    p.setFont(f)
                    p.setPen(QColor(4, 10, 18, 235))
                    sid = getattr(site, "station_id", "")
                    p.drawText(QRectF(q.x() - 34 + 1, q.y() - 24 + 1, 68, 14), Qt.AlignHCenter, sid)
                    p.setPen(QColor("#ffe0a3"))
                    p.drawText(QRectF(q.x() - 34, q.y() - 24, 68, 14), Qt.AlignHCenter, sid)

        # Active place pin and selected live pick.
        plat, plon, plabel = self._place()
        self._draw_pin(p, plat, plon, plabel if self.show_labels else "")
        if self.selected is not None:
            self._draw_selected(p)

        # Explicit status when no frames or the feed is unavailable.
        if self.show_reflectivity and not self.live_frames:
            msg = self.live_error or self.live_status or "Live radar frames are not loaded."
            self._draw_live_warning(p, f"LIVE RADAR UNAVAILABLE — {msg}")

    def _draw_chrome(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        f = QFont("DejaVu Sans", 8)
        f.setBold(True)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
        p.setFont(f)
        if self.layer_mode == "live_radar":
            frame = self.current_live_frame()
            _, _, label = self._place()
            if frame is not None and frame.is_forecast:
                title = "LIVE RADAR  ·  NOWCAST (FORECAST)  ·  REFLECTIVITY (dBZ)"
                title_col = AMBER
            else:
                title = "LIVE RADAR  ·  OBSERVED  ·  REFLECTIVITY (dBZ)"
                title_col = "#7cc8ff"
            if frame is not None:
                src = (frame.attribution or frame.source or "live radar").split("/")[0].strip()
                sub = f"{label} · {frame.label or 'live'} · {src} · units dBZ, not rainfall rate"
            else:
                sub = f"{label} · no live radar frame available · not clear air"
        elif self.layer_mode == "replay":
            title = "OBSERVED  ·  HISTORICAL REPLAY  ·  REFLECTIVITY (dBZ)"
            title_col = AMBER
            sub = "KTLX · 20 May 2013 · column-maximum reflectivity · units dBZ"
        else:
            title = "OFFICIAL ALERTS  ·  LIVE LOCATION"
            title_col = "#ff9b9b"
            _, _, label = self._place()
            sub = f"{label} · official NWS alert polygons where geometry is provided"
        p.setPen(QColor(6, 13, 22, 215))
        p.drawText(16, 23, title)
        p.setPen(QColor(title_col))
        p.drawText(15, 22, title)
        f2 = QFont("DejaVu Sans", 8)
        p.setFont(f2)
        p.setPen(QColor(MUTED))
        p.drawText(15, 38, sub)

        # North arrow: geographic north is always screen-up on this projection.
        cx, cy = w - 30.0, 30.0
        p.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
        p.setBrush(QColor(8, 17, 28, 175))
        p.drawEllipse(QPointF(cx, cy), 17, 17)
        p.setPen(QPen(QColor(TEXT), 1.8))
        p.drawLine(QPointF(cx, cy + 9), QPointF(cx, cy - 8))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(AMBER))
        tri = QPolygonF([QPointF(cx, cy - 12), QPointF(cx - 4, cy - 3), QPointF(cx + 4, cy - 3)])
        p.drawPolygon(tri)
        p.setPen(QColor(TEXT))
        f3 = QFont("DejaVu Sans", 7)
        f3.setBold(True)
        p.setFont(f3)
        p.drawText(QRectF(cx - 10, cy + 19, 20, 12), Qt.AlignCenter, "N")

        # Scale bar.
        ppk = self.px_per_km()
        km = 10 if 10 * ppk <= 180 else 5
        length = km * ppk
        x0, y0 = 18.0, h - 28.0
        p.setPen(QPen(QColor(6, 13, 22, 220), 4.0))
        p.drawLine(QPointF(x0, y0), QPointF(x0 + length, y0))
        p.setPen(QPen(QColor(TEXT), 1.8))
        p.drawLine(QPointF(x0, y0), QPointF(x0 + length, y0))
        p.drawLine(QPointF(x0, y0 - 4), QPointF(x0, y0 + 4))
        p.drawLine(QPointF(x0 + length, y0 - 4), QPointF(x0 + length, y0 + 4))
        p.setFont(f3)
        p.drawText(QRectF(x0, y0 - 19, max(60.0, length), 14), Qt.AlignLeft | Qt.AlignVCenter, f"{km} km")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.layer_mode == "live_radar" and self._auto_fetch_tiles:
            self._tile_timer.start()

    def hideEvent(self, event) -> None:
        self._invalidate_tile_fetch()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._invalidate_tile_fetch(clear_images=True)
        super().closeEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.layer_mode == "live_radar" and self._auto_fetch_tiles:
            self._tile_timer.start()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        if self.layer_mode == "live_radar":
            self._paint_live_radar(p)
            self._draw_chrome(p)
            p.end()
            return
        self._draw_basemap(p)

        if self.layer_mode == "replay":
            ref = self._cursor_ref()
            present = ref is not None and not ref.missing
            vol_a = self.state.frame_volume() if present else None
            if present and vol_a is not None:
                w = self.width()
                if self.compare:
                    idx_b, ref_b = self.compare_frame()
                    vol_b = self.state.frame_volume(idx_b) if (ref_b is not None and not ref_b.missing) else None
                    split_x = self.split_fraction * w
                    self._draw_radar(p, vol_a, QRectF(0, 0, split_x, self.height()))
                    if vol_b is not None:
                        self._draw_radar(p, vol_b, QRectF(split_x, 0, w - split_x, self.height()))
                    self._draw_towns(p)
                    self._draw_compare_chrome(p)
                else:
                    self._draw_radar(p, vol_a, None)
                    self._draw_towns(p)
                self._draw_pin(p, *STORM_CENTER, "Moore, OK")
                self._draw_selected(p)
            else:
                # Missing or unavailable slot: blank out every radar pixel, marker and split.
                self._draw_missing(p, ref)
        else:
            self._draw_alerts(p)
            lat, lon, label = self._place()
            self._draw_pin(p, lat, lon, label)
            feed = self.state.alerts
            msg = ""
            if feed is None:
                msg = "Alert feed not loaded. This is not an all-clear."
            elif not feed.current_alerts():
                msg = feed.detail or ("No active alerts returned for this location."
                                      if feed.state == "none" else "Alert feed unavailable. This is not an all-clear.")
            else:
                with_geom = sum(1 for a in feed.current_alerts() if a.geometry is not None)
                no_geom = len(feed.current_alerts()) - with_geom
                msg = f"{len(feed.current_alerts())} active official alert(s) · {with_geom} with geometry"
                if no_geom:
                    msg += f" · {no_geom} without geometry (listed in the side panel)"
            if msg:
                box_w = min(self.width() - 48.0, 560.0)
                box = QRectF((self.width() - box_w) / 2.0, self.height() - 76.0, box_w, 42.0)
                p.setPen(QPen(QColor(BORDER), 1.0))
                p.setBrush(QColor(8, 17, 28, 226))
                p.drawRoundedRect(box, 9, 9)
                p.setPen(QColor("#d6e3ef"))
                f = QFont("DejaVu Sans", 8)
                p.setFont(f)
                p.drawText(box.adjusted(12, 2, -12, -2), Qt.AlignCenter | Qt.TextWordWrap, msg)
        self._draw_chrome(p)
        p.end()


class DbzLegend(QWidget):
    """Vertical reflectivity legend in dBZ with text labels (not colour alone)."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.setFixedSize(190, 190)
        self.setAccessibleName("Reflectivity legend in dBZ")
        self.setAccessibleDescription("Reflectivity scale from 5 to 70 dBZ. This is reflectivity, not rainfall rate.")
        self.setToolTip("Reflectivity in dBZ — the instrument's returned power, not a rainfall rate.")
        if hasattr(state, "settingsChanged"):
            state.settingsChanged.connect(self.update)

    def entries(self) -> list[tuple[int, str]]:
        return legend_entries(bool(getattr(self.state, "accessible_palette", False)))

    def value_range(self) -> tuple[int, int]:
        entries = self.entries()
        return entries[0][0], entries[-1][0]

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        entries = self.entries()
        x, top, width, height = 6.0, 6.0, 16.0, 142.0
        seg = height / len(entries)
        f = QFont("DejaVu Sans", 7)
        f.setBold(True)
        p.setFont(f)
        for i, (step, color) in enumerate(entries):
            y = top + height - (i + 1) * seg
            p.fillRect(QRectF(x, y, width, seg + 0.6), QColor(color))
            if step % 10 == 0:
                p.setPen(QColor(TEXT))
                p.drawText(QRectF(x + width + 8, y - 2, 44, seg + 4), Qt.AlignLeft | Qt.AlignVCenter, str(step))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 44), 1.0))
        p.drawRect(QRectF(x, top, width, height))
        p.setPen(QColor(AMBER))
        f2 = QFont("DejaVu Sans", 8)
        f2.setBold(True)
        p.setFont(f2)
        p.drawText(QRectF(x + width + 46, top, 110, 16), Qt.AlignLeft | Qt.AlignVCenter, "dBZ")
        p.setPen(QColor(MUTED))
        f3 = QFont("DejaVu Sans", 7)
        p.setFont(f3)
        p.drawText(QRectF(0, top + height + 6, self.width(), 14), Qt.AlignLeft | Qt.AlignVCenter,
                   "Reflectivity, not rainfall rate")
        p.drawText(QRectF(0, top + height + 20, self.width(), 14), Qt.AlignLeft | Qt.AlignVCenter,
                   "≥ 70 is the top colour band")
        p.end()


class InspectorPanel(QFrame):
    """Text route to the value beneath the pointer; never colour-only."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("cardAlt")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.MinimumExpanding)
        self.setMinimumHeight(220)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 10, 11, 11)
        lay.setSpacing(5)
        head = QHBoxLayout()
        title = QLabel("INSPECTOR")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        self.quality_pill = Pill("NO SELECTION", "muted")
        head.addWidget(self.quality_pill)
        lay.addLayout(head)
        self.title_label = QLabel("Select a point")
        self.title_label.setObjectName("cardTitle")
        self.title_label.setWordWrap(True)
        lay.addWidget(self.title_label)
        self.value_label = QLabel("— dBZ")
        self.value_label.setStyleSheet("font-size: 24px; font-weight: 700; color: #f3f7fb;")
        lay.addWidget(self.value_label)
        self.meta_label = QLabel("Click the reflectivity layer to inspect a composite value.")
        self.meta_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        self.meta_label.setWordWrap(True)
        lay.addWidget(self.meta_label)
        self.body_label = QLabel("")
        self.body_label.setStyleSheet("color: #d5e1ed; font-size: 11px;")
        self.body_label.setWordWrap(True)
        self.body_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.body_label)
        self.source_label = QLabel("")
        self.source_label.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        self.source_label.setWordWrap(True)
        self.source_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.source_label)

    def set_hint(self, text: str = "Click the map to inspect a value, height quality and source.") -> None:
        self.quality_pill.set_state("NO SELECTION", "muted")
        self.title_label.setText("Select a point")
        self.value_label.setText("— dBZ")
        self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #f3f7fb;")
        self.meta_label.setText(text)
        self.body_label.setText("")
        self.source_label.setText("")

    def set_empty(self, text: str) -> None:
        self.quality_pill.set_state("NO VALUE", "muted")
        self.title_label.setText("Nothing to inspect")
        self.value_label.setText("No value")
        self.value_label.setStyleSheet("font-size: 22px; font-weight: 650; color: #9fb2c6;")
        self.meta_label.setText(text)
        self.body_label.setText("")
        self.source_label.setText("")

    def set_sample(self, sample: VolumeSample | None) -> None:
        if sample is None:
            self.set_empty("No editable or stale radar value is kept for this slot.")
            return
        if sample.dbz is None:
            self.quality_pill.set_state("OUTSIDE COVERAGE", "muted")
            self.title_label.setText("No radar value at this point")
            self.value_label.setText("No value")
            self.value_label.setStyleSheet("font-size: 22px; font-weight: 650; color: #9fb2c6;")
        else:
            tone_name = "live" if sample.quality == "measured_gate" else ("amber" if sample.quality == "estimated_gridding" else "muted")
            short_label = {
                "measured_gate": "MEASURED GATE",
                "estimated_gridding": "GRIDDED ESTIMATE",
            }.get(sample.quality, sample.quality_label.upper())
            self.quality_pill.set_state(short_label, tone_name)
            self.title_label.setText("Column-maximum reflectivity")
            self.value_label.setText(f"{sample.dbz:.1f} dBZ")
            self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #f3f7fb;")
        stamp = format_utc(sample.scan_time, "%Y-%m-%d %H:%M:%S UTC")
        self.meta_label.setText(
            f"{_fmt_coord(sample.lat, sample.lon)}\nScan time: {stamp} · 2D column maximum · no height selected here"
        )
        self.body_label.setText(sample.derivation)
        contrib = f" · scan {sample.contributing_scan}" if sample.contributing_scan else ""
        self.source_label.setText(f"Source ID: {sample.source_id or sample.frame_id}{contrib}")

    def set_alerts(self, feed: AlertFeed | None) -> None:
        if feed is None:
            self.quality_pill.set_state("NOT LOADED", "muted")
            self.title_label.setText("No alert feed loaded")
            self.value_label.setText("—")
            self.value_label.setStyleSheet("font-size: 22px; font-weight: 650; color: #9fb2c6;")
            self.meta_label.setText("This is not an all-clear. Refresh the location to check official alerts.")
            self.body_label.setText("")
            self.source_label.setText("")
            return
        current = feed.current_alerts()
        if feed.state == "active" and current:
            self.quality_pill.set_state(f"{len(current)} ACTIVE ALERT" + ("S" if len(current) != 1 else ""), "red")
            self.title_label.setText(current[0].event if len(current) == 1 else "Active official alerts")
            self.value_label.setText(str(len(current)))
            self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #ffb3b3;")
            lines: list[str] = []
            for a in current:
                head = f"{a.event} · {a.sender_name or 'issuing authority'}"
                when = f"Expires {format_utc(a.expires or a.ends, '%a %b %d, %H:%M UTC')}"
                geom = "polygon on map" if a.geometry is not None else "no geometry — see text alert"
                instruction = (a.instruction or a.description or "Follow instructions from the issuing authority.").strip()
                if len(instruction) > 360:
                    instruction = instruction[:357].rstrip() + "…"
                lines.append(f"{head}\n{when} · {geom}\nOriginal instruction: {instruction}")
            self.body_label.setText("\n\n".join(lines))
            self.source_label.setText("Source: NWS alerts feed. Official text is passed through unchanged; MIST does not issue or edit alerts.")
            self.meta_label.setText(feed.detail or "")
            return
        if feed.state == "unavailable":
            self.quality_pill.set_state("FEED UNAVAILABLE", "amber")
            self.title_label.setText("Alert feed unavailable")
            self.value_label.setText("No check")
            self.value_label.setStyleSheet("font-size: 22px; font-weight: 650; color: #ffe2ad;")
            self.meta_label.setText(feed.detail or "Alert feed unavailable. This is not an all-clear.")
            self.body_label.setText("Missing alert coverage is never treated as 'no alerts'. Check weather.gov or NOAA Weather Radio.")
            self.source_label.setText(f"Source: {feed.url or 'api.weather.gov/alerts/active'}")
            return
        if feed.state == "none":
            self.quality_pill.set_state("NO ACTIVE ALERTS", "muted")
            self.title_label.setText("No active alerts returned")
            self.value_label.setText("0")
            self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #d6e3ef;")
            self.meta_label.setText(feed.detail or "No active alerts returned for this location.")
            self.body_label.setText("This is not a guarantee of safety and does not replace official warning channels.")
            self.source_label.setText(f"Source: {feed.url or 'api.weather.gov/alerts/active'}")
            return
        # sample / replay / loading
        self.quality_pill.set_state(feed.state.upper() or "UNKNOWN", "amber" if feed.state == "sample" else "muted")
        self.title_label.setText("Alerts are not current")
        self.value_label.setText("—")
        self.value_label.setStyleSheet("font-size: 22px; font-weight: 650; color: #9fb2c6;")
        self.meta_label.setText(feed.detail or "Alerts are not treated as current in this mode.")
        self.body_label.setText("Archived or sample alerts are never current warnings. Return to a live location to check the alert feed.")
        self.source_label.setText(f"Source: {feed.url or 'api.weather.gov/alerts/active'}")


    def set_live_pick(self, place_label: str, lat: float, lon: float, dist_km: float, bearing_deg: float,
                      alert: OfficialAlert | None, feed: AlertFeed | None) -> None:
        """Inspector content for a live radar map click or alert-popup selection."""
        if alert is not None:
            from ..radar.live_tiles import alert_category

            cat = alert_category(alert)
            label = {
                "tornado_warning": "TORNADO WARNING",
                "severe_warning": "SEVERE WEATHER WARNING",
                "flash_flood_warning": "FLASH FLOOD WARNING",
                "watch": "WATCH",
                "advisory": "ADVISORY",
            }.get(cat, "OFFICIAL ALERT")
            tone_name = "red" if "warning" in cat else ("amber" if cat == "watch" else "blue")
            self.quality_pill.set_state(label, tone_name)
            self.title_label.setText(alert.event)
            self.value_label.setText(label.replace("WARNING", "Warn").replace("ADVISORY", "Adv").title())
            self.value_label.setStyleSheet("font-size: 22px; font-weight: 700; color: #ffb3b3;" if "warning" in cat else "font-size: 22px; font-weight: 700; color: #ffe2ad;")
            expiry = format_utc(alert.expires or alert.ends, "%a %b %d, %H:%M UTC")
            where = f"{dist_km:.1f} km {bearing_deg:.0f}° from {place_label}"
            self.meta_label.setText(
                f"{_fmt_coord(lat, lon)} · {where}\n"
                f"Expires {expiry} · Severity {alert.severity} · {alert.sender_name or 'issuing authority'}"
            )
            parts: list[str] = []
            if alert.headline:
                parts.append(alert.headline.strip())
            if alert.area_desc:
                parts.append("Area: " + alert.area_desc.strip())
            desc = (alert.description or "").strip()
            if desc:
                parts.append(desc if len(desc) <= 520 else desc[:517].rstrip() + "…")
            instr = (alert.instruction or "").strip()
            if instr:
                parts.append("Original instruction: " + (instr if len(instr) <= 520 else instr[:517].rstrip() + "…"))
            self.body_label.setText("\n\n".join(parts) or "Official alert text was not included in the feed.")
            self.source_label.setText(
                f"Source: NWS official alerts feed · {alert.url or (feed.url if feed is not None else '')} · MIST does not issue or edit alerts."
            )
            return
        cat_label = "LIVE RADAR"
        self.quality_pill.set_state(cat_label, "live")
        self.title_label.setText("Map location (live radar)")
        self.value_label.setText(f"{dist_km:.1f} km")
        self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #f3f7fb;")
        self.meta_label.setText(
            f"{_fmt_coord(lat, lon)} · {dist_km:.1f} km at {bearing_deg:.0f}° from {place_label}\n"
            "Click an alert polygon to open its official headline, expiry and instruction."
        )
        if feed is None:
            msg = "Alert feed not loaded. This is not an all-clear."
        elif feed.state == "unavailable":
            msg = (feed.detail or "Alert feed unavailable.") + " This is not an all-clear."
        elif feed.state == "none":
            msg = "No active alerts returned for this location as of the feed time."
        else:
            with_geom = sum(1 for a in feed.current_alerts() if a.geometry is not None)
            no_geom = len(feed.current_alerts()) - with_geom
            msg = "No active alert polygon covers this point."
            if no_geom:
                msg += f" {no_geom} active alert(s) have no geometry; read them in the alert panel."
        self.body_label.setText(msg)
        self.source_label.setText("Source: NWS official alerts feed; live reflectivity from RainViewer/IEM. Units dBZ, not rainfall rate.")


class RadarRoomWorkspace(QWidget):
    """Radar Room workspace: live radar tiles, replay, shared cursor, inspector."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.layer_mode = "replay"
        self._live_frames: list[LiveRadarTileFrame] = []
        self._live_index = 0
        self._live_playing = False
        self._live_loading = False
        self._live_worker_code = ""
        self._live_runnable: _LiveFramesRunnable | None = None
        self._closed = False
        self._current_place_id = getattr(getattr(state, "place", None), "id", None)
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(750)
        self._live_timer.timeout.connect(self._advance_live)
        self.setMinimumSize(760, 540)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        # ---- header ---------------------------------------------------
        head = QHBoxLayout()
        head.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel("Radar Room")
        title.setObjectName("pageTitle")
        subtitle = QLabel("A map that tells you what you are looking at.")
        subtitle.setObjectName("muted")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        head.addLayout(titles)
        head.addStretch(1)
        loc_label = QLabel("LOCATION")
        loc_label.setObjectName("small")
        head.addWidget(loc_label)
        self.location_combo = QComboBox()
        self.location_combo.setObjectName("radarLocationSwitcher")
        self.location_combo.setMinimumWidth(190)
        self.location_combo.setAccessibleName("Choose location for Radar Room")
        self.location_combo.setToolTip("Switch the active location. Today, Radar Room and Storm Lab stay in sync.")
        self.location_combo.currentIndexChanged.connect(self._on_location_combo_changed)
        head.addWidget(self.location_combo)
        self.observed_pill = Pill("OBSERVED", "blue")
        self.mode_pill = Pill("HISTORICAL REPLAY", "amber")
        head.addWidget(self.observed_pill, 0, Qt.AlignVCenter)
        head.addWidget(self.mode_pill, 0, Qt.AlignVCenter)
        root.addLayout(head)

        # ---- map + side panel ----------------------------------------
        body = QHBoxLayout()
        body.setSpacing(10)
        map_card = QFrame()
        map_card.setObjectName("card")
        map_lay = QVBoxLayout(map_card)
        map_lay.setContentsMargins(0, 0, 0, 0)
        map_lay.setSpacing(0)
        self.map_view = RadarMapView(state)
        map_lay.addWidget(self.map_view, 1)
        attr_row = QWidget()
        attr_lay = QHBoxLayout(attr_row)
        attr_lay.setContentsMargins(12, 6, 12, 7)
        attr_lay.setSpacing(8)
        self.attribution_label = QLabel(
            "Vector basemap: MIST, no third-party tiles; radar: NOAA NEXRAD Level II KTLX, 20 May 2013, derived dBZ."
        )
        self.attribution_label.setObjectName("small")
        self.attribution_label.setWordWrap(True)
        attr_lay.addWidget(self.attribution_label, 1)
        map_lay.addWidget(attr_row)
        body.addWidget(map_card, 1)

        side_content = QWidget()
        side_content.setObjectName("radarSideContent")
        side = QVBoxLayout(side_content)
        side.setContentsMargins(0, 0, 6, 0)
        side.setSpacing(10)
        layer_card = QFrame()
        layer_card.setObjectName("card")
        layer_card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        lc = QVBoxLayout(layer_card)
        lc.setContentsMargins(11, 10, 11, 11)
        lc.setSpacing(7)
        layers_title = QLabel("LAYERS")
        layers_title.setObjectName("sectionTitle")
        lc.addWidget(layers_title)
        self.btn_layer_replay = QPushButton("Reflectivity (dBZ) · replay")
        self.btn_layer_replay.setProperty("role", "seg")
        self.btn_layer_replay.setProperty("active", True)
        self.btn_layer_replay.setToolTip("Archived KTLX reflectivity replay from the offline pack. Units are dBZ, not rainfall rate.")
        self.btn_layer_replay.setAccessibleName("Reflectivity in decibels of Z, archived replay layer")
        self.btn_layer_live = QPushButton("Live location · official alerts")
        self.btn_layer_live.setProperty("role", "seg")
        self.btn_layer_live.setProperty("active", False)
        self.btn_layer_live.setToolTip("Show the selected place and current official NWS alert polygons where geometry is provided.")
        self.btn_layer_live.setAccessibleName("Live location with official alerts")
        self.btn_layer_replay.clicked.connect(lambda: self.set_layer("replay"))
        self.btn_layer_live.clicked.connect(lambda: self.set_layer("live"))
        self.btn_layer_live_radar = QPushButton("Live radar · observed + nowcast")
        self.btn_layer_live_radar.setProperty("role", "seg")
        self.btn_layer_live_radar.setProperty("active", False)
        self.btn_layer_live_radar.setToolTip("Keyless live animated radar composites from RainViewer (past 2 h + nowcast), with IEM composite fallback.")
        self.btn_layer_live_radar.setAccessibleName("Live radar tiles, observed and forecast")
        self.btn_layer_live_radar.clicked.connect(lambda: self.set_layer("live_radar"))
        for b in (self.btn_layer_replay, self.btn_layer_live_radar, self.btn_layer_live):
            b.setMinimumHeight(30)
            b.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        lc.addWidget(self.btn_layer_replay)
        lc.addWidget(self.btn_layer_live_radar)
        lc.addWidget(self.btn_layer_live)
        lc.addWidget(HLine())
        toggle_title = QLabel("MAP LAYERS")
        toggle_title.setObjectName("sectionTitle")
        lc.addWidget(toggle_title)
        self.toggle_reflectivity = QPushButton("Base Reflectivity")
        self.toggle_alerts = QPushButton("Alert Polygons")
        self.toggle_locations = QPushButton("Saved Locations")
        self.toggle_radar_sites = QPushButton("Radar Sites")
        self.toggle_labels = QPushButton("Labels")
        for btn, tip in (
            (self.toggle_reflectivity, "Show or hide the radar reflectivity layer (dBZ)."),
            (self.toggle_alerts, "Show or hide official NWS alert polygons, colour-coded by severity."),
            (self.toggle_locations, "Show or hide saved location markers."),
            (self.toggle_radar_sites, "Show or hide nearby WSR-88D radar site markers."),
            (self.toggle_labels, "Show or hide map labels and station IDs."),
        ):
            btn.setCheckable(True)
            btn.setChecked(True)
            btn.setProperty("role", "toggle")
            btn.setMinimumHeight(30)
            btn.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            btn.setToolTip(tip)
            btn.setAccessibleName(tip)
            btn.toggled.connect(self._apply_layer_toggles)
            lc.addWidget(btn)
        lc.addWidget(HLine())
        legend_title = QLabel("REFLECTIVITY")
        legend_title.setObjectName("sectionTitle")
        lc.addWidget(legend_title)
        self.legend = DbzLegend(state)
        lc.addWidget(self.legend)
        side.addWidget(layer_card, 0)

        self.inspector = InspectorPanel()
        side.addWidget(self.inspector, 0)
        side.addStretch(1)
        # Scroll the whole side column so layer buttons keep their height instead
        # of being squeezed into thin bars on shorter windows.
        self.side_scroll = QScrollArea()
        self.side_scroll.setObjectName("radarSideScroll")
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QFrame.NoFrame)
        self.side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.side_scroll.setWidget(side_content)
        self.side_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.side_scroll.setFixedWidth(234)
        body.addWidget(self.side_scroll, 0)
        root.addLayout(body, 1)

        # ---- controls -------------------------------------------------
        controls = QFrame()
        controls.setObjectName("card")
        cl = QVBoxLayout(controls)
        cl.setContentsMargins(12, 9, 12, 10)
        cl.setSpacing(8)
        row1 = QHBoxLayout()
        row1.setSpacing(7)
        self.btn_prev = QPushButton("‹ Prev")
        self.btn_prev.setProperty("role", "ghost")
        self.btn_prev.setToolTip("Previous timeline slot, including an explicit missing slot (Left arrow)")
        self.btn_play = QPushButton("Play")
        self.btn_play.setProperty("role", "primary")
        self.btn_play.setToolTip("Play or pause the shared radar loop (Space)")
        self.btn_next = QPushButton("Next ›")
        self.btn_next.setProperty("role", "ghost")
        self.btn_next.setToolTip("Next timeline slot, including an explicit missing slot (Right arrow)")
        self.btn_latest = QPushButton("Latest")
        self.btn_latest.setProperty("role", "ghost")
        self.btn_latest.setToolTip("Jump to the newest scan in the replay")
        for b in (self.btn_prev, self.btn_play, self.btn_next, self.btn_latest):
            b.setFocusPolicy(Qt.TabFocus)
            row1.addWidget(b)
        self.btn_prev.clicked.connect(lambda: self._on_transport("prev"))
        self.btn_next.clicked.connect(lambda: self._on_transport("next"))
        self.btn_play.clicked.connect(lambda: self._on_transport("play"))
        self.btn_latest.clicked.connect(lambda: self._on_transport("latest"))
        row1.addSpacing(6)
        self.frame_label = QLabel("")
        self.frame_label.setStyleSheet(f"color: {AMBER}; font-size: 12px; font-weight: 700;")
        row1.addWidget(self.frame_label)
        self.gap_pill = Pill("FRAME MISSING · NO OBSERVATION", "red")
        row1.addWidget(self.gap_pill)
        row1.addStretch(1)
        self.cursor_hint = QLabel("Shared cursor")
        self.cursor_hint.setObjectName("small")
        row1.addWidget(self.cursor_hint)
        cl.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        op_label = QLabel("Opacity")
        op_label.setObjectName("muted")
        row2.addWidget(op_label)
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.setFixedWidth(140)
        self.opacity_slider.setToolTip("Change only the radar overlay opacity; the basemap and labels stay visible.")
        self.opacity_slider.setAccessibleName("Radar overlay opacity")
        self.opacity_value = QLabel("100%")
        self.opacity_value.setObjectName("small")
        self.opacity_value.setFixedWidth(34)
        row2.addWidget(self.opacity_slider)
        row2.addWidget(self.opacity_value)
        row2.addSpacing(8)
        self.compare_button = QPushButton("Compare")
        self.compare_button.setProperty("role", "ghost")
        self.compare_button.setCheckable(True)
        self.compare_button.setToolTip("Compare the shared cursor frame (A) with another frame (B) using a draggable split.")
        row2.addWidget(self.compare_button)
        self.compare_combo = QComboBox()
        self.compare_combo.setMinimumWidth(132)
        self.compare_combo.setToolTip("Frame B for the right side of the comparison")
        self.compare_combo.setAccessibleName("Compare frame B")
        row2.addWidget(self.compare_combo)
        self.compare_hint = QLabel("Drag the amber split line; click a side to inspect it.")
        self.compare_hint.setObjectName("small")
        row2.addWidget(self.compare_hint)
        row2.addStretch(1)
        cl.addLayout(row2)

        # Live radar transport + scrubber (visible only in live radar mode).
        self.live_controls = QWidget()
        live_row = QHBoxLayout(self.live_controls)
        live_row.setContentsMargins(0, 0, 0, 0)
        live_row.setSpacing(8)
        self.live_time_label = QLabel("LIVE RADAR")
        self.live_time_label.setStyleSheet(f"color: {AMBER}; font-size: 12px; font-weight: 700;")
        live_row.addWidget(self.live_time_label)
        self.live_scrubber = QSlider(Qt.Horizontal)
        self.live_scrubber.setRange(0, 0)
        self.live_scrubber.setMinimumWidth(170)
        self.live_scrubber.setToolTip("Scrub past 2 hours of observed frames and the short-range nowcast.")
        self.live_scrubber.setAccessibleName("Live radar frame scrubber")
        self.live_scrubber.valueChanged.connect(self._on_live_scrubber)
        live_row.addWidget(self.live_scrubber)
        self.live_status_label = QLabel("Live radar: waiting for frames")
        self.live_status_label.setObjectName("small")
        self.live_status_label.setWordWrap(True)
        live_row.addWidget(self.live_status_label, 1)
        self.live_retry_btn = QPushButton("Retry live radar")
        self.live_retry_btn.setProperty("role", "ghost")
        self.live_retry_btn.setToolTip("Fetch the live radar frame index again (keyless RainViewer/IEM).")
        self.live_retry_btn.clicked.connect(self.refresh_live)
        live_row.addWidget(self.live_retry_btn)
        self.live_controls.setVisible(False)
        cl.addWidget(self.live_controls)
        root.addWidget(controls)

        # ---- connections ---------------------------------------------
        self.opacity_slider.valueChanged.connect(self._on_opacity)
        self.compare_button.toggled.connect(self._on_compare_toggled)
        self.compare_combo.currentIndexChanged.connect(self._on_compare_combo)
        self.map_view.sampleChanged.connect(self._on_sample)
        self.map_view.liveLocationPicked.connect(self._on_live_picked)
        state.cursorChanged.connect(self._on_cursor_changed)
        state.playingChanged.connect(self._on_playing_changed)
        state.alertsChanged.connect(self._on_alerts_changed)
        state.snapshotChanged.connect(self._on_snapshot_changed)
        if hasattr(state, "settingsChanged"):
            state.settingsChanged.connect(self._on_settings_changed)
        if hasattr(state, "liveRadarChanged"):
            try:
                state.liveRadarChanged.connect(self._on_live_radar_changed)
            except Exception:
                pass
        if hasattr(state, "appModeChanged"):
            try:
                state.appModeChanged.connect(self._on_app_mode_changed)
            except Exception:
                pass
        if hasattr(state, "offlineChanged"):
            try:
                state.offlineChanged.connect(self._on_offline_changed)
            except Exception:
                pass
        for sig_name in ("locationsChanged", "configChanged"):
            sig = getattr(state, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(self._refresh_location_combo)
                except Exception:
                    pass

        populate_location_combo(self.location_combo, self.state)
        self._populate_compare_combo()
        self._on_cursor_changed()
        self._on_playing_changed(bool(getattr(state, "playing", False)))
        # Live app mode starts on live radar tiles; replay/sample/offline keeps the archive.
        if self._is_live_app():
            self.set_layer("live_radar")
            frames = list(getattr(state, "live_radar_frames", None) or [])
            if frames:
                self.set_live_frames(frames)
            else:
                QTimer.singleShot(150, self._auto_refresh_live)
        else:
            self._enable_layer_toggles("replay")

    # ---- public helpers used by the shell and tests ------------------
    def _refresh_location_combo(self) -> None:
        if getattr(self, "_closed", False):
            return
        populate_location_combo(self.location_combo, self.state)

    def _on_location_combo_changed(self, index: int) -> None:
        if index < 0:
            return
        place_id = self.location_combo.itemData(index)
        if not place_id or place_id == getattr(getattr(self.state, "place", None), "id", None):
            return
        select_state_location(self.state, place_id)

    def _on_offline_changed(self, offline: bool) -> None:
        if self._closed:
            return
        self._refresh_location_combo()
        if offline:
            if self.layer_mode == "live_radar":
                self.set_layer("replay")
        elif self._is_live_app() and self.layer_mode == "replay":
            # Returning online in LIVE mode restores the live radar layer.
            self.set_layer("live_radar")

    def _is_live_app(self) -> bool:
        mode = getattr(self.state, "app_mode", None)
        is_live = mode == AppMode.LIVE or getattr(mode, "value", None) == "live"
        if not is_live or bool(getattr(self.state, "offline", False)):
            return False
        place = getattr(self.state, "place", None)
        if place is None or bool(getattr(place, "sample", False)):
            return False
        return True

    def set_layer(self, mode: str) -> None:
        if mode not in {"replay", "live", "live_radar"}:
            return
        self.layer_mode = mode
        self.map_view.set_layer_mode(mode)
        _set_active(self.btn_layer_replay, mode == "replay")
        _set_active(self.btn_layer_live, mode == "live")
        _set_active(self.btn_layer_live_radar, mode == "live_radar")
        self.compare_button.blockSignals(True)
        self.compare_button.setChecked(False)
        self.compare_button.blockSignals(False)
        self.compare_combo.setVisible(False)
        self.compare_hint.setVisible(False)
        self.compare_button.setEnabled(mode == "replay")
        self.compare_button.setToolTip(
            "Compare the shared cursor frame (A) with another frame (B) using a draggable split."
            if mode == "replay" else "Two-frame comparison is available in Historical Replay only."
        )
        for b in (self.btn_prev, self.btn_next, self.btn_latest, self.btn_play):
            b.setEnabled(mode != "live")
            if mode != "replay":
                b.setToolTip("Replay transport is for the historical timeline; live radar uses the live scrubber."
                             if mode == "live_radar" else "Archival replay transport is hidden in the alerts-only live layer.")
        self._stop_live_playback()
        self.live_controls.setVisible(mode == "live_radar")
        self._enable_layer_toggles(mode)
        if mode == "replay":
            self.observed_pill.set_state("OBSERVED", "blue")
            self.mode_pill.set_state("HISTORICAL REPLAY", "amber")
            self.attribution_label.setText(
                "Vector basemap: MIST, no third-party tiles; radar: NOAA NEXRAD Level II KTLX, 20 May 2013, derived dBZ."
            )
            self._on_cursor_changed()
        elif mode == "live":
            self.mode_pill.set_state("LIVE LOCATION", "live")
            self.observed_pill.set_state("OFFICIAL ALERTS", "red")
            self.attribution_label.setText(
                "Vector basemap: MIST, no third-party tiles; alert polygons: NOAA NWS official alerts (where geometry is provided)."
            )
            self.frame_label.setText("Archived radar hidden")
            self.gap_pill.setVisible(False)
            self.inspector.set_alerts(self.state.alerts)
        else:
            self.observed_pill.set_state("OBSERVED · LIVE", "blue")
            self.mode_pill.set_state("LIVE RADAR", "live")
            self.attribution_label.setText(
                "Radar: RainViewer live + nowcast composite (IEM NEXRAD fallback) · Basemap: Esri World Dark Gray / OpenStreetMap · Alerts: NOAA NWS · dBZ, not rainfall rate."
            )
            self.gap_pill.setVisible(False)
            if not self._is_live_app():
                self._live_frames = []
                self.map_view.set_live_frames([])
                self.map_view.set_live_status(
                    "Live radar needs online LIVE mode. Turn Offline off or choose a real location.", error=True)
            else:
                frames = list(getattr(self.state, "live_radar_frames", None) or [])
                if frames and not self._live_frames:
                    self.set_live_frames(frames)
                elif self._live_frames:
                    self.set_live_frames(self._live_frames)
                elif not self._live_loading:
                    self._auto_refresh_live()
            self._update_live_controls()
            if not self._live_frames:
                self.inspector.set_hint("Live radar: click the map to inspect a location, or an alert polygon to open its official details.")
        self._on_playing_changed(bool(getattr(self.state, "playing", False)))
        self.map_view.update()

    def _enable_layer_toggles(self, mode: str) -> None:
        in_live = mode == "live_radar"
        for btn, active, tip in (
            (self.toggle_reflectivity, in_live, "Show or hide the radar reflectivity layer (dBZ)."),
            (self.toggle_alerts, in_live, "Show or hide official NWS alert polygons, colour-coded by severity."),
            (self.toggle_locations, in_live, "Show or hide saved location markers (live radar map)."),
            (self.toggle_radar_sites, in_live, "Show or hide nearby WSR-88D radar site markers (live radar map)."),
            (self.toggle_labels, in_live, "Show or hide map labels and station IDs (live radar map)."),
        ):
            btn.setEnabled(active)
            btn.setToolTip(tip if active else "Available on the live radar layer; the archived replay has a fixed KTLX region.")
        self.map_view.show_reflectivity = bool(self.toggle_reflectivity.isChecked()) if in_live else True
        self.map_view.show_alerts = bool(self.toggle_alerts.isChecked()) if in_live else False
        self.map_view.show_locations = bool(self.toggle_locations.isChecked()) if in_live else False
        self.map_view.show_radar_sites = bool(self.toggle_radar_sites.isChecked()) if in_live else False
        self.map_view.show_labels = bool(self.toggle_labels.isChecked()) if in_live else True

    def _apply_layer_toggles(self, *_args) -> None:
        if self.layer_mode != "live_radar":
            return
        self.map_view.show_reflectivity = bool(self.toggle_reflectivity.isChecked())
        self.map_view.show_alerts = bool(self.toggle_alerts.isChecked())
        self.map_view.show_locations = bool(self.toggle_locations.isChecked())
        self.map_view.show_radar_sites = bool(self.toggle_radar_sites.isChecked())
        self.map_view.show_labels = bool(self.toggle_labels.isChecked())
        if not self.map_view.show_reflectivity:
            self.map_view._tile_images = {k: v for k, v in self.map_view._tile_images.items() if k[0] == "base"}
        self.map_view.update()

    # ---- live radar layer --------------------------------------------
    def set_live_frames(self, frames: list[LiveRadarTileFrame], index: int | None = None) -> None:
        self._live_frames = list(frames or [])
        if index is None:
            past = [i for i, f in enumerate(self._live_frames) if not f.is_forecast]
            index = past[-1] if past else (len(self._live_frames) - 1 if self._live_frames else 0)
        self._live_index = max(0, min(len(self._live_frames) - 1, int(index))) if self._live_frames else 0
        self._live_loading = False
        self.map_view.set_live_frames(self._live_frames, self._live_index)
        self._update_live_controls()

    def _update_live_controls(self) -> None:
        n = len(self._live_frames)
        self.live_scrubber.blockSignals(True)
        self.live_scrubber.setRange(0, max(0, n - 1))
        self.live_scrubber.setValue(self._live_index)
        self.live_scrubber.setEnabled(n > 1)
        self.live_scrubber.blockSignals(False)
        frame = self._current_live_frame()
        if frame is not None:
            tag = "NOWCAST (FORECAST)" if frame.is_forecast else "OBSERVED"
            self.live_time_label.setText(f"{frame.label or 'Live'} · {tag}")
            self.live_status_label.setText(
                f"LIVE RADAR · {tag} · {n} frame(s) · {n - self._live_index} to end · dBZ, not rainfall rate"
            )
            self.live_status_label.setStyleSheet(f"color: {AMBER if frame.is_forecast else MUTED}; font-size: 11px;")
            self.live_retry_btn.setVisible(False)
        elif self._live_loading:
            self.live_time_label.setText("LIVE RADAR · loading")
            self.live_status_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
            self.live_status_label.setText("Requesting live radar frame index from RainViewer/IEM…")
            self.live_retry_btn.setVisible(False)
        else:
            self.live_time_label.setText("LIVE RADAR · unavailable")
            msg = self.map_view.live_error or self.map_view.live_status or "No live radar frames returned"
            self.live_status_label.setStyleSheet("color: #ffb3b3; font-size: 11px;")
            self.live_status_label.setText(f"LIVE RADAR UNAVAILABLE — {msg}")
            self.live_retry_btn.setVisible(True)
        if self.layer_mode == "live_radar":
            self.frame_label.setText(self.live_time_label.text())
            for b in (self.btn_prev, self.btn_next, self.btn_latest, self.btn_play):
                b.setEnabled(bool(n))
            if not n and not self._live_playing:
                self.btn_play.setText("Play")

    def _current_live_frame(self) -> LiveRadarTileFrame | None:
        if 0 <= self._live_index < len(self._live_frames):
            return self._live_frames[self._live_index]
        return None

    def _set_live_index(self, index: int) -> None:
        if not self._live_frames:
            return
        idx = max(0, min(len(self._live_frames) - 1, int(index)))
        self._live_index = idx
        self.map_view.set_live_frame_index(idx)
        self._update_live_controls()

    def _on_live_scrubber(self, value: int) -> None:
        if self.layer_mode != "live_radar":
            return
        self._stop_live_playback()
        self._set_live_index(int(value))

    def _advance_live(self) -> None:
        if self.layer_mode != "live_radar" or not self._live_frames:
            self._stop_live_playback()
            return
        self._set_live_index((self._live_index + 1) % len(self._live_frames))

    def _stop_live_playback(self) -> None:
        if self._live_timer.isActive():
            self._live_timer.stop()
        self._live_playing = False
        if self.layer_mode == "live_radar":
            self.btn_play.setText("Play")

    def _on_transport(self, action: str) -> None:
        if self.layer_mode == "live_radar":
            if action == "play":
                if not self._live_frames:
                    return
                if self._live_playing:
                    self._stop_live_playback()
                else:
                    self._live_playing = True
                    self._live_timer.start()
                    self.btn_play.setText("Pause")
            elif action == "prev":
                self._stop_live_playback()
                if self._live_frames:
                    self._set_live_index((self._live_index - 1) % len(self._live_frames))
            elif action == "next":
                self._stop_live_playback()
                if self._live_frames:
                    self._set_live_index((self._live_index + 1) % len(self._live_frames))
            elif action == "latest":
                self._stop_live_playback()
                if self._live_frames:
                    past = [i for i, f in enumerate(self._live_frames) if not f.is_forecast]
                    self._set_live_index(past[-1] if past else len(self._live_frames) - 1)
            return
        if action == "prev":
            self.state.step_cursor(-1, include_missing=True)
        elif action == "next":
            self.state.step_cursor(1, include_missing=True)
        elif action == "play":
            self.state.toggle_play()
        elif action == "latest":
            self._jump_latest()

    def _auto_refresh_live(self) -> None:
        if self.layer_mode != "live_radar" or not self._is_live_app():
            return
        if os.environ.get("MIST_DISABLE_LIVE_RADAR", "").strip().lower() in {"1", "true", "yes"}:
            return
        if not self._live_frames and not self._live_loading:
            self.refresh_live()

    def refresh_live(self) -> None:
        """Load live radar frames in a background worker (never on the UI thread)."""
        if self._closed:
            return
        if self.layer_mode != "live_radar":
            # Explicit retry/live action from another layer switches to live radar.
            self.set_layer("live_radar")
        if not self._is_live_app():
            self.map_view.set_live_status(
                "Live radar needs online LIVE mode. Turn Offline off or choose a real location.", error=True)
            self._live_loading = False
            self._update_live_controls()
            return
        if self._live_loading:
            return
        state_refresh = getattr(self.state, "refresh_radar", None)
        if callable(state_refresh) and hasattr(self.state, "live_radar_frames"):
            self._live_loading = True
            self.map_view.set_live_status("Requesting live radar frames…", error=False)
            self._update_live_controls()
            try:
                state_refresh()
            except Exception as exc:  # noqa: BLE001
                self._live_loading = False
                self.map_view.set_live_status(str(exc), error=True)
                self._update_live_controls()
            return
        self._live_loading = True
        self.map_view.set_live_status("Requesting live radar frames…", error=False)
        self._update_live_controls()
        runnable = _LiveFramesRunnable()
        self._live_runnable = runnable

        def ok(frames):
            try:
                self._on_live_frames_ok(frames)
            except RuntimeError:
                pass

        def failed(message):
            try:
                self._on_live_frames_failed(message)
            except RuntimeError:
                pass

        runnable.signals.ok.connect(ok)
        runnable.signals.failed.connect(failed)
        QThreadPool.globalInstance().start(runnable)

    def _on_live_frames_ok(self, frames) -> None:
        if self._closed:
            return
        self._live_loading = False
        self._live_runnable = None
        if not frames:
            self._on_live_frames_failed("No live radar frames returned")
            return
        self.map_view.set_live_status("", error=False)
        self.set_live_frames(list(frames))
        # Keep state's cached frame list in sync when available (no signal recursion).
        try:
            if hasattr(self.state, "live_radar_frames"):
                self.state.live_radar_frames = list(frames)
        except Exception:
            pass

    def _on_live_frames_failed(self, message: str) -> None:
        if self._closed:
            return
        self._live_loading = False
        self._live_runnable = None
        self._live_frames = []
        self.map_view.set_live_frames([])
        self.map_view.set_live_status(str(message), error=True)
        self._update_live_controls()

    def _on_live_radar_changed(self) -> None:
        if self._closed:
            return
        frames = list(getattr(self.state, "live_radar_frames", None) or [])
        status = str(getattr(self.state, "live_radar_status", "") or "")
        self._live_loading = False
        if self.layer_mode != "live_radar":
            return
        if frames:
            self.map_view.set_live_status(status or "", error=False)
            self.set_live_frames(frames)
        elif status and status != "Not fetched":
            self._on_live_frames_failed(status.replace("Live radar unavailable: ", ""))
        elif self._is_live_app():
            self._auto_refresh_live()

    def _on_app_mode_changed(self, _mode=None) -> None:
        if self._closed:
            return
        self._refresh_location_combo()
        if self._is_live_app() and self.layer_mode == "replay":
            self.set_layer("live_radar")
            frames = list(getattr(self.state, "live_radar_frames", None) or [])
            if frames:
                self.set_live_frames(frames)
            else:
                self._auto_refresh_live()
        elif not self._is_live_app() and self.layer_mode == "live_radar":
            self.set_layer("replay")

    def _on_live_picked(self, lat: float, lon: float, alert) -> None:
        if self.layer_mode != "live_radar":
            return
        place = getattr(self.state, "place", None)
        try:
            from ..radar.live_tiles import bearing_deg, haversine_km

            dist = haversine_km(place.lat, place.lon, lat, lon) if place is not None else 0.0
            bearing = bearing_deg(place.lat, place.lon, lat, lon) if place is not None else 0.0
        except Exception:
            dist, bearing = 0.0, 0.0
        label = getattr(place, "label", "location") if place is not None else "location"
        self.inspector.set_live_pick(label, lat, lon, dist, bearing, alert, self.state.alerts)

    def _jump_latest(self) -> None:
        present = self.state.cursor.present_indices()
        if present:
            self.state.set_cursor_index(present[-1])

    # ---- updates ------------------------------------------------------
    def _populate_compare_combo(self, preferred: str | None = None) -> None:
        self.compare_combo.blockSignals(True)
        self.compare_combo.clear()
        for ref in self.state.cursor.frames:
            if ref.missing:
                continue
            self.compare_combo.addItem(ref.label, ref.frame_id)
        if preferred:
            idx = self.compare_combo.findData(preferred)
            if idx >= 0:
                self.compare_combo.setCurrentIndex(idx)
        self.compare_combo.blockSignals(False)

    def _default_compare_b(self) -> str:
        refs = [f for f in self.state.cursor.frames if not f.missing]
        if not refs:
            return ""
        cur = self.state.cursor.current()
        if cur is None:
            return refs[0].frame_id
        cur_i = self.state.pack.frame_index(cur.frame_id)
        later = [f for f in refs if self.state.pack.frame_index(f.frame_id) > cur_i]
        if later:
            return later[0].frame_id
        earlier = [f for f in refs if self.state.pack.frame_index(f.frame_id) < cur_i]
        return earlier[-1].frame_id if earlier else refs[0].frame_id

    def _on_opacity(self, value: int) -> None:
        self.opacity_value.setText(f"{int(value)}%")
        self.map_view.set_opacity(int(value) / 100.0)

    def _on_compare_toggled(self, checked: bool) -> None:
        if self.layer_mode != "replay":
            checked = False
        self.compare_combo.setVisible(bool(checked))
        self.compare_hint.setVisible(bool(checked))
        if not checked:
            self.map_view.set_compare(False, "")
            return
        preferred = self.map_view.frame_b or self._default_compare_b()
        idx = self.compare_combo.findData(preferred)
        if idx < 0 and self.compare_combo.count():
            idx = 0
        if idx >= 0:
            self.compare_combo.blockSignals(True)
            self.compare_combo.setCurrentIndex(idx)
            self.compare_combo.blockSignals(False)
            preferred = self.compare_combo.itemData(idx) or preferred
        self.map_view.set_compare(True, preferred)

    def _on_compare_combo(self, _index: int) -> None:
        if not self.compare_button.isChecked():
            return
        frame_id = self.compare_combo.currentData() or ""
        self.map_view.set_compare(True, frame_id)

    def _on_cursor_changed(self) -> None:
        if self.layer_mode == "live_radar":
            return
        cur = self.state.cursor.current()
        self._populate_compare_combo(preferred=self.map_view.frame_b if self.map_view.compare else None)
        if cur is None:
            self.frame_label.setText("No frame")
            self.gap_pill.setVisible(False)
        elif cur.missing:
            self.frame_label.setText(f"{cur.label} · missing slot")
            self.gap_pill.setVisible(True)
        else:
            self.frame_label.setText(f"{cur.label} · observed")
            self.gap_pill.setVisible(False)
        if self.layer_mode == "replay":
            self.map_view.clear_selection()
            if cur is not None and cur.missing:
                self.inspector.set_empty(
                    "Frame missing — no value is displayed. No smoothed or repeated frame is substituted. "
                    "Step to an available scan to inspect it."
                )
            elif cur is None:
                self.inspector.set_empty("No replay frame is selected.")
            else:
                self.inspector.set_hint("Click the reflectivity layer to inspect a column-maximum value, its quality and source.")
            if self.compare_button.isChecked():
                if not self.map_view.frame_b:
                    chosen = self._default_compare_b()
                    idx = self.compare_combo.findData(chosen)
                    if idx >= 0:
                        self.compare_combo.blockSignals(True)
                        self.compare_combo.setCurrentIndex(idx)
                        self.compare_combo.blockSignals(False)
                        self.map_view.set_compare(True, chosen)
        self.map_view.update()

    def _on_playing_changed(self, playing: bool) -> None:
        if self.layer_mode == "live_radar":
            self.btn_play.setText("Pause" if self._live_playing else "Play")
            self.btn_play.setEnabled(bool(self._live_frames))
            self.btn_prev.setEnabled(bool(self._live_frames))
            self.btn_next.setEnabled(bool(self._live_frames))
            self.btn_latest.setEnabled(bool(self._live_frames))
            return
        active = bool(playing) and self.layer_mode == "replay"
        self.btn_play.setText("Pause" if active else "Play")
        self.btn_play.setEnabled(self.layer_mode == "replay")
        self.btn_prev.setEnabled(self.layer_mode == "replay")
        self.btn_next.setEnabled(self.layer_mode == "replay")
        self.btn_latest.setEnabled(self.layer_mode == "replay")

    def _on_sample(self, sample: VolumeSample | None) -> None:
        if self.layer_mode != "replay":
            return
        if sample is None:
            ref = self.state.cursor.current()
            if ref is not None and ref.missing:
                self.inspector.set_empty("Frame missing — no value is displayed for this slot.")
            else:
                self.inspector.set_empty("No radar value at this point. Unknown space is not clear air.")
            return
        self.inspector.set_sample(sample)

    def _on_alerts_changed(self) -> None:
        if self.layer_mode == "live":
            self.inspector.set_alerts(self.state.alerts)
        elif self.layer_mode == "live_radar":
            pick = self.map_view.last_live_pick
            if pick is not None:
                self._on_live_picked(*pick)
        self.map_view.update()

    def _on_snapshot_changed(self) -> None:
        if self._closed:
            return
        self._refresh_location_combo()
        place_id = getattr(getattr(self.state, "place", None), "id", None)
        place_changed = place_id != self._current_place_id
        if place_changed:
            self._current_place_id = place_id
            self.map_view.reset_view()
            self.map_view.last_live_pick = None
            self.map_view.selected = None
            self.map_view.current_alert = None
        if self.layer_mode == "live":
            self.inspector.set_alerts(self.state.alerts)
            self.map_view.update()
        elif self.layer_mode == "live_radar":
            if place_changed:
                self.inspector.set_hint(
                    "Live radar: click the map to inspect a location, or an alert polygon to open its official details."
                )
            if self._is_live_app():
                frames = list(getattr(self.state, "live_radar_frames", None) or [])
                if frames and not self._live_frames:
                    self.set_live_frames(frames)
                elif not self._live_frames and not self._live_loading:
                    self._auto_refresh_live()
                if place_changed:
                    self.map_view._invalidate_tile_fetch()
                    self.map_view.update()
                    self.map_view._tile_timer.start()
                self.map_view.update()

    def hideEvent(self, event) -> None:
        self._stop_live_playback()
        try:
            self._live_timer.stop()
        except Exception:
            pass
        self.map_view._invalidate_tile_fetch()
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._closed:
            return
        if self.layer_mode == "live_radar" and self._is_live_app():
            self.map_view._tile_timer.start()
            if not self._live_frames and not self._live_loading:
                self._auto_refresh_live()

    def closeEvent(self, event) -> None:
        self._closed = True
        self._live_loading = False
        self._live_runnable = None
        self._stop_live_playback()
        try:
            self._live_timer.stop()
        except Exception:
            pass
        if hasattr(self, "map_view"):
            self.map_view._invalidate_tile_fetch(clear_images=True)
        super().closeEvent(event)

    def _on_settings_changed(self) -> None:
        self.legend.update()
        self.map_view.update()


__all__ = [
    "DbzLegend",
    "InspectorPanel",
    "RadarMapView",
    "RadarRoomWorkspace",
    "STORM_CENTER",
    "composite_rgba",
    "geometry_to_path",
]
