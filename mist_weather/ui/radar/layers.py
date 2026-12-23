"""Radar Room package internals (layers, canvas, controls, workspace).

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
import time
from datetime import datetime, timezone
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
    QRadialGradient,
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

from ...contracts import (
    QUALITY_GATE,
    QUALITY_GRIDDED,
    QUALITY_NONE,
    AlertFeed,
    AppMode,
    DerivedVolume,
    LightningStrike,
    LiveRadarTileFrame,
    OfficialAlert,
    SpcLocationRisk,
    SpcOutlookPolygon,
    StormCellTrack,
    VolumeSample,
)
from ...radar.colormap import dbz_to_rgb, legend_entries
from ...radar.pack import sample_composite
from ...util import format_utc
from ..theme import (
    ACCENT,
    ACCENT_HOVER,
    ACCENT_WASH,
    ACTIVE_BORDER,
    AMBER,
    AMBER_BG,
    AMBER_DIM,
    BLUE,
    BORDER,
    BORDER_HAIRLINE,
    CANVAS,
    DEEP_NAVY,
    DIM,
    GRAPHITE,
    INK_NAVY,
    LIVE_RED,
    MUTED,
    PANEL,
    PANEL_ALT,
    SEVERE_AMBER,
    SPC_COLORS,
    SPC_RISK_RANK,
    TEXT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    role,
    tone,
)
from ..cell_detail import CellDetailCard
from ..widgets import HLine, Pill, populate_location_combo, select_state_location

# Moore / south Oklahoma City area. Coordinates are approximate town centres,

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


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _compass8(deg: float) -> str:
    names = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    try:
        idx = int(round((float(deg) % 360.0) / 45.0)) % 8
    except (TypeError, ValueError):
        idx = 0
    return names[idx]


def _strike_age_seconds(strike: LightningStrike, now: datetime | None = None) -> float:
    age = getattr(strike, "age_seconds", 0.0) or 0.0
    if age > 0:
        return float(age)
    stamp = getattr(strike, "timestamp_utc", None)
    if stamp is not None:
        try:
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            ref = now or datetime.now(timezone.utc)
            return max(0.0, (ref - stamp).total_seconds())
        except Exception:
            return 0.0
    return 0.0


def _cell_stroke_hex(peak_dbz: float) -> str:
    try:
        peak = float(peak_dbz)
    except (TypeError, ValueError):
        peak = 0.0
    if peak >= 65:
        return "#e879f9"
    if peak >= 60:
        return "#ef4444"
    if peak >= 55:
        return "#fb923c"
    if peak >= 50:
        return "#f59e0b"
    if peak >= 45:
        return "#facc15"
    return "#2dd4bf"


def _rings_to_path(rings: Iterable[Iterable[tuple[float, float]]], project: Callable[[float, float], QPointF]) -> QPainterPath:
    """Build a screen-space path from (lat, lon) rings."""
    path = QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    for ring in rings or []:
        pts = list(ring or [])
        if len(pts) < 3:
            continue
        try:
            first = pts[0]
            path.moveTo(project(float(first[0]), float(first[1])))
            for lat, lon in pts[1:]:
                path.lineTo(project(float(lat), float(lon)))
            path.closeSubpath()
        except (TypeError, ValueError, IndexError):
            continue
    return path


def _spc_risk_tone(rank: int) -> str:
    if rank >= 5:
        return "red"
    if rank >= 3:
        return "amber"
    if rank >= 1:
        return "live"
    return "muted"


def _dbz_qcolor(dbz: float, accessible: bool = False) -> QColor:
    try:
        rgb = np.asarray(dbz_to_rgb(float(dbz), accessible=accessible), dtype=float).reshape(-1)[:3]
        if rgb.size >= 3:
            return QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))
    except Exception:
        pass
    return QColor("#38bdf8")


def _ring_latlon(ring: object) -> list[tuple[float, float]] | None:
    """Convert one GeoJSON ring to finite (lat, lon) points, or None if invalid."""
    if not isinstance(ring, list) or len(ring) < 3:
        return None
    pts: list[tuple[float, float]] = []
    for pos in ring:
        try:
            lon, lat = float(pos[0]), float(pos[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return None
        pts.append((lat, lon))
    return pts


def _geometry_rings(geometry: dict | None) -> list[list[tuple[float, float]]]:
    """Valid (lat, lon) rings for GeoJSON Polygon / MultiPolygon geometry."""
    if not isinstance(geometry, dict):
        return []
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not isinstance(coords, list):
        return []
    polygons: list = []
    if gtype == "Polygon":
        polygons = [coords]
    elif gtype == "MultiPolygon":
        polygons = coords
    else:
        return []
    rings: list[list[tuple[float, float]]] = []
    for poly in polygons:
        if not isinstance(poly, list):
            continue
        for ring in poly:
            pts = _ring_latlon(ring)
            if pts is not None:
                rings.append(pts)
    return rings


def has_polygon_geometry(geometry: dict | None) -> bool:
    """True only when the geometry can draw a polygon (not a Point or empty)."""
    return bool(_geometry_rings(geometry))


def _geometry_points(geometry: dict | None) -> list[tuple[float, float]]:
    """Return (lat, lon) points for GeoJSON Polygon / MultiPolygon geometry."""
    pts: list[tuple[float, float]] = []
    for ring in _geometry_rings(geometry):
        pts.extend(ring)
    return pts


def geometry_to_path(geometry: dict | None, project: Callable[[float, float], QPointF]) -> QPainterPath:
    """Build a screen-space QPainterPath from GeoJSON Polygon/MultiPolygon.

    ``project`` takes (lat, lon) and returns a QPointF. Unknown, empty or
    non-finite geometry returns an empty path. Rings are closed; holes use the
    odd-even fill rule. A malformed ring is skipped without dropping the rest.
    """
    path = QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    for pts in _geometry_rings(geometry):
        try:
            first = pts[0]
            path.moveTo(project(float(first[0]), float(first[1])))
            for lat, lon in pts[1:]:
                path.lineTo(project(float(lat), float(lon)))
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
        from ...radar.live_tiles import fetch_basemap_tile_bytes, fetch_radar_tile_bytes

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
    def __init__(self, cache=None):
        super().__init__()
        self.cache = cache
        self.signals = _LiveFrameSignals()

    def run(self) -> None:
        from ...radar.live_tiles import fetch_live_radar_frames

        try:
            frames = fetch_live_radar_frames(cache=self.cache)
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


class _SpcSignals(QObject):
    done = Signal(int, str, list)


class _SpcRunnable(QRunnable):
    """Background loader for one keyless SPC outlook layer."""

    def __init__(self, day: int, product: str, *, cache=None, offline: bool = False):
        super().__init__()
        self.day = int(day)
        self.product = str(product or "cat")
        self.cache = cache
        self.offline = bool(offline)
        self.signals = _SpcSignals()

    def run(self) -> None:
        from ..providers.spc import SpcProvider

        try:
            polygons = SpcProvider(cache=self.cache, offline=self.offline).fetch_layer(self.day, self.product)
        except Exception:
            polygons = []
        try:
            self.signals.done.emit(self.day, self.product, list(polygons or []))
        except RuntimeError:
            pass


