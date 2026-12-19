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
from datetime import datetime
from typing import Callable, Iterable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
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
    DerivedVolume,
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
from .widgets import HLine, Pill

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


class RadarMapView(QWidget):
    """Pan/zoom 2D map with replay reflectivity, comparison and picking."""

    sampleChanged = Signal(object)   # VolumeSample | None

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
        self.layer_mode = "replay"           # replay | live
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
        if mode not in {"replay", "live"}:
            return
        self.layer_mode = mode
        self.compare = False if mode != "replay" else self.compare
        self.selected = None
        self.last_sample = None
        self.frame_b = ""
        self.reset_view()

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
        if self.layer_mode == "live":
            lat, lon, _ = self._place()
            return lat, lon
        return self._storm_center()

    def _base_px_per_km(self) -> float:
        w, h = max(1, self.width()), max(1, self.height())
        clat, clon = self._center_lat_lon()
        if self.layer_mode == "live":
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
                sample = self.sample_at_screen(pos.x(), pos.y())
                if sample is None and self.layer_mode == "replay":
                    self.sampleChanged.emit(None)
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
            p.setBrush(QColor(255, 92, 92, 56))
            p.setPen(QPen(QColor("#ff9b9b"), 1.8))
            p.drawPath(path)

    def _draw_chrome(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        f = QFont("DejaVu Sans", 8)
        f.setBold(True)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
        p.setFont(f)
        if self.layer_mode == "replay":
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

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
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


class RadarRoomWorkspace(QWidget):
    """Radar Room workspace: map, layers, shared cursor controls, inspector."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.layer_mode = "replay"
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

        side = QVBoxLayout()
        side.setSpacing(10)
        layer_card = QFrame()
        layer_card.setObjectName("card")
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
        lc.addWidget(self.btn_layer_replay)
        lc.addWidget(self.btn_layer_live)
        lc.addWidget(HLine())
        legend_title = QLabel("REFLECTIVITY")
        legend_title.setObjectName("sectionTitle")
        lc.addWidget(legend_title)
        self.legend = DbzLegend(state)
        lc.addWidget(self.legend)
        side.addWidget(layer_card)

        self.inspector = InspectorPanel()
        inspector_scroll = QScrollArea()
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setFrameShape(QFrame.NoFrame)
        inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inspector_scroll.setWidget(self.inspector)
        inspector_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        inspector_scroll.setMinimumHeight(220)
        side.addWidget(inspector_scroll, 1)
        side_host = QWidget()
        side_host.setFixedWidth(228)
        side_host.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        body.addWidget(side_host, 0)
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
        self.btn_prev.clicked.connect(lambda: self.state.step_cursor(-1, include_missing=True))
        self.btn_next.clicked.connect(lambda: self.state.step_cursor(1, include_missing=True))
        self.btn_play.clicked.connect(self.state.toggle_play)
        self.btn_latest.clicked.connect(self._jump_latest)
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
        root.addWidget(controls)

        # ---- connections ---------------------------------------------
        self.opacity_slider.valueChanged.connect(self._on_opacity)
        self.compare_button.toggled.connect(self._on_compare_toggled)
        self.compare_combo.currentIndexChanged.connect(self._on_compare_combo)
        self.map_view.sampleChanged.connect(self._on_sample)
        state.cursorChanged.connect(self._on_cursor_changed)
        state.playingChanged.connect(self._on_playing_changed)
        state.alertsChanged.connect(self._on_alerts_changed)
        state.snapshotChanged.connect(self._on_snapshot_changed)
        if hasattr(state, "settingsChanged"):
            state.settingsChanged.connect(self._on_settings_changed)

        self._populate_compare_combo()
        self._on_cursor_changed()
        self._on_playing_changed(bool(getattr(state, "playing", False)))

    # ---- public helpers used by the shell and tests ------------------
    def set_layer(self, mode: str) -> None:
        if mode not in {"replay", "live"}:
            return
        self.layer_mode = mode
        self.map_view.set_layer_mode(mode)
        _set_active(self.btn_layer_replay, mode == "replay")
        _set_active(self.btn_layer_live, mode == "live")
        self.compare_button.blockSignals(True)
        self.compare_button.setChecked(False)
        self.compare_button.blockSignals(False)
        self.compare_combo.setVisible(False)
        self.compare_hint.setVisible(False)
        if mode == "replay":
            self.observed_pill.set_state("OBSERVED", "blue")
            self.mode_pill.set_state("HISTORICAL REPLAY", "amber")
            self.attribution_label.setText(
                "Vector basemap: MIST, no third-party tiles; radar: NOAA NEXRAD Level II KTLX, 20 May 2013, derived dBZ."
            )
            self._on_cursor_changed()
        else:
            self.mode_pill.set_state("LIVE LOCATION", "live")
            self.observed_pill.set_state("OFFICIAL ALERTS", "red")
            self.attribution_label.setText(
                "Vector basemap: MIST, no third-party tiles; alert polygons: NOAA NWS official alerts (where geometry is provided)."
            )
            self.frame_label.setText("Archived radar hidden")
            self.gap_pill.setVisible(False)
            self.inspector.set_alerts(self.state.alerts)
        self._on_playing_changed(bool(getattr(self.state, "playing", False)))
        self.map_view.update()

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
        active = bool(playing) and self.layer_mode == "replay"
        self.btn_play.setText("Pause" if active else "Play")
        self.btn_play.setEnabled(self.layer_mode == "replay")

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
        self.map_view.update()

    def _on_snapshot_changed(self) -> None:
        if self.layer_mode == "live":
            self.inspector.set_alerts(self.state.alerts)
            self.map_view.update()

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
