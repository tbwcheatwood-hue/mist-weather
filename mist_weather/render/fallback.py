"""2D QPainter fallback for Storm Lab when OpenGL 3.3 is not available.

It uses the same public API and signals as VolumeRenderWidget, draws the real
vertical slice from the offline pack with the coverage mask intact, and supports
click-to-inspect and slice dragging.
"""
from __future__ import annotations

import math
import statistics
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from ..contracts import DerivedVolume, QUALITY_GATE, QUALITY_GRIDDED, QUALITY_NONE
from ..radar.colormap import legend_entries
from . import (
    AMBER,
    INK_NAVY,
    MUTED,
    TEXT,
    CameraState,
    clamp_slice_fraction,
    data_fracs_to_latlonz,
    slice_index,
    slice_latitude,
    slice_rgba,
    world_to_data_fracs,
)


def _f(v: float) -> QPointF:
    return QPointF(float(v))


def slice_rgba_axis(volume: DerivedVolume, fraction: float, *, axis: str = "lat",
                    cinematic: bool = False, threshold_dbz: float | None = None) -> np.ndarray:
    """RGBA8 image of a vertical cut plane. Row 0 is the lowest height level.

    ``lat`` cuts east-west at a latitude fraction (default, historical slice).
    ``lon`` cuts north-south at a longitude fraction (RHI-style cross-section).
    Unknown space stays alpha 0; an optional dBZ threshold masks weak echoes.
    """
    frac = clamp_slice_fraction(fraction)
    if str(axis).lower().startswith("lon"):
        ix = int(round(frac * (volume.nx - 1)))
        dbz = np.asarray(volume.dbz[:, :, ix], dtype=np.float32)
        quality = np.asarray(volume.quality[:, :, ix], dtype=np.uint8)
    else:
        iy = int(round(frac * (volume.ny - 1)))
        dbz = np.asarray(volume.dbz[:, iy, :], dtype=np.float32)
        quality = np.asarray(volume.quality[:, iy, :], dtype=np.uint8)
    from ..radar.colormap import dbz_to_rgb

    rgb = dbz_to_rgb(dbz, accessible=False)
    rgba = np.zeros(dbz.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    strength = np.clip((np.nan_to_num(dbz, nan=-30.0) + 5.0) / 18.0, 0.30, 1.0)
    alpha = np.where(quality == QUALITY_GATE, 0.95, np.where(quality == QUALITY_GRIDDED, 0.66, 0.0)) * strength
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    if cinematic:
        lift = rgba[..., :3].astype(np.float32) * np.array([1.08, 1.02, 0.94], dtype=np.float32)
        rgba[..., :3] = np.clip(lift, 0, 255).astype(np.uint8)
    rgba[quality == QUALITY_NONE, :] = 0
    if threshold_dbz is not None and threshold_dbz > -900.0:
        below = np.isfinite(dbz) & (dbz < float(threshold_dbz))
        rgba[below, 3] = 0
    return np.ascontiguousarray(rgba)


class FallbackSliceWidget(QWidget):
    """QPainter-only vertical slice. No OpenGL, no GPU assumptions."""

    pointPicked = Signal(float, float, float)
    frameRendered = Signal(float)
    rendererFailed = Signal(str)
    sliceFractionChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 380)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
        self.setAccessibleName("Storm Lab 2D vertical slice")
        self.setAccessibleDescription(
            "Two-dimensional fallback view of the east-west vertical radar slice. "
            "Click the slice to inspect a value."
        )
        self._volume: DerivedVolume | None = None
        self._rgba: np.ndarray | None = None
        self._rgba_cache: np.ndarray | None = None
        self._rgba_key: tuple | None = None
        self._slice_fraction = 0.5
        self._slice_axis = "lat"
        self._threshold_dbz = -999.0
        self._elevation_km: float | None = None
        self._mode_label = "HISTORICAL REPLAY"
        self._cinematic = False
        self._selected: tuple[float, float, float] | None = None
        self._frame_intervals: deque[float] = deque(maxlen=30)
        self._last_frame_ts: float | None = None
        self._fps = 0.0
        self._paint_samples: deque[float] = deque(maxlen=30)
        self._camera = CameraState()
        self._drag_mode: str | None = None
        self._press_pos = QPointF()
        self._press_fraction = 0.5
        self._moved = False
        self.last_frame_ms = 0.0
        self.gl_info = {
            "adapter": "QPainter 2D fallback",
            "renderer": "QPainter 2D fallback",
            "version": "n/a",
            "max_texture_size": 0,
            "is_gpu": False,
            "fallback": True,
        }

    # ---- shared API ---------------------------------------------------
    def set_volume(self, volume: DerivedVolume | None) -> None:
        self._volume = volume
        self._rgba_key = None
        self._rgba_cache = None
        self._rgba = None
        if volume is not None:
            self._rebuild_slice()
        self.update()

    def volume(self) -> DerivedVolume | None:
        return self._volume

    def set_slice_fraction(self, fraction: float) -> None:
        new = clamp_slice_fraction(fraction)
        if abs(new - self._slice_fraction) > 1e-6:
            self._slice_fraction = new
            self._rebuild_slice()
            self.update()

    def slice_fraction(self) -> float:
        return self._slice_fraction

    def set_slice_axis(self, axis: str) -> None:
        axis = "lon" if str(axis).lower().startswith("lon") else "lat"
        if axis != self._slice_axis:
            self._slice_axis = axis
            self._rebuild_slice()
            self.update()

    def slice_axis(self) -> str:
        return self._slice_axis

    def set_threshold_dbz(self, value: float) -> None:
        try:
            val = float(value)
        except (TypeError, ValueError):
            val = -999.0
        if abs(val - self._threshold_dbz) > 1e-6:
            self._threshold_dbz = val
            self._rebuild_slice()
            self.update()

    def threshold_dbz(self) -> float:
        return self._threshold_dbz

    def set_elevation_km(self, km: float | None) -> None:
        try:
            val = None if km is None else float(km)
        except (TypeError, ValueError):
            val = None
        if self._volume is not None and val is not None:
            val = max(self._volume.z_min_km, min(self._volume.z_max_km, val))
        self._elevation_km = val
        self.update()

    def elevation_km(self) -> float | None:
        return self._elevation_km

    def set_mode_label(self, label: str) -> None:
        self._mode_label = str(label or "HISTORICAL REPLAY")
        self.update()

    def telemetry(self) -> dict:
        return {
            "renderer": "QPainter 2D fallback",
            "adapter": "QPainter 2D fallback",
            "version": "n/a",
            "fallback": True,
            "is_gpu": False,
            "fps": self._fps,
            "paint_ms_median": statistics.median(self._paint_samples) if self._paint_samples else self.last_frame_ms,
            "last_frame_ms": self.last_frame_ms,
        }

    def set_cinematic(self, enabled: bool) -> None:
        self._cinematic = bool(enabled)
        self._rgba_key = None
        self._rebuild_slice()
        self.update()

    def cinematic(self) -> bool:
        return self._cinematic

    def preset_view(self, name: str) -> None:
        # The fallback is a fixed 2D cross-section; presets are accepted for API
        # compatibility and only affect the compass hint.
        presets = {
            "orbit": CameraState(-38.0, 24.0, 1.0),
            "overhead": CameraState(0.0, 82.0, 1.0),
            "side": CameraState(-80.0, 6.0, 1.0),
        }
        self._camera = presets.get(str(name).lower(), presets["orbit"]).copy()
        self.update()

    def reset_view(self) -> None:
        self.preset_view("orbit")

    def set_selected_point(self, lat: float | None, lon: float | None, z_km: float | None) -> None:
        if lat is None or lon is None or z_km is None:
            self._selected = None
        else:
            self._selected = (float(lat), float(lon), float(z_km))
        self.update()

    # ---- geometry -----------------------------------------------------
    def _slice_rect(self) -> QRectF:
        w, h = self.width(), self.height()
        left = max(64.0, w * 0.085)
        right = w - 132.0
        top = max(58.0, h * 0.10)
        bottom = h - 54.0
        if right - left < 120:
            right = left + max(120.0, w - left - 24)
        if bottom - top < 100:
            bottom = top + max(100.0, h - top - 24)
        return QRectF(left, top, max(120.0, right - left), max(100.0, bottom - top))

    def _rebuild_slice(self) -> None:
        vol = self._volume
        if vol is None:
            self._rgba = None
            self._rgba_key = None
            return
        if self._slice_axis == "lat" and self._threshold_dbz <= -900.0:
            key = (vol.frame_id, slice_index(vol, self._slice_fraction), self._cinematic, self._slice_axis)
            if key == self._rgba_key and self._rgba is not None:
                return
            self._rgba = slice_rgba(vol, self._slice_fraction, cinematic=self._cinematic)
        else:
            key = (vol.frame_id, self._slice_axis, round(self._slice_fraction, 6), self._cinematic,
                   round(self._threshold_dbz, 3))
            if key == self._rgba_key and self._rgba is not None:
                return
            self._rgba = slice_rgba_axis(vol, self._slice_fraction, axis=self._slice_axis,
                                       cinematic=self._cinematic, threshold_dbz=self._threshold_dbz)
        self._rgba_key = key

    def pick_at(self, x: float, y: float) -> tuple[float, float, float] | None:
        vol = self._volume
        if vol is None:
            return None
        rect = self._slice_rect()
        if not rect.contains(QPointF(x, y)):
            return None
        xf = (x - rect.left()) / rect.width()
        yf = 1.0 - (y - rect.top()) / rect.height()
        if self._slice_axis == "lon":
            lat = vol.lat_min + xf * (vol.lat_max - vol.lat_min)
            lon = vol.lon_min + self._slice_fraction * (vol.lon_max - vol.lon_min)
            z = vol.z_min_km + yf * (vol.z_max_km - vol.z_min_km)
            return float(lat), float(lon), float(z)
        lat, lon, z = data_fracs_to_latlonz(vol, xf, yf, self._slice_fraction)
        return lat, lon, z

    # ---- events -------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._press_pos = event.position()
            self._press_fraction = self._slice_fraction
            self._moved = False
            # The bottom edge line of the slice is the drag handle.
            rect = self._slice_rect()
            if abs(event.position().y() - rect.bottom()) <= 14:
                self._drag_mode = "slice"
            else:
                self._drag_mode = "pick"
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_mode == "slice" and (event.buttons() & Qt.LeftButton):
            dy = event.position().y() - self._press_pos.y()
            if abs(dy) > 2:
                self._moved = True
            self.set_slice_fraction(self._press_fraction - dy / max(120.0, self.height() * 0.65))
            self.sliceFractionChanged.emit(self._slice_fraction)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._drag_mode:
            if self._drag_mode == "pick" and not self._moved:
                picked = self.pick_at(event.position().x(), event.position().y())
                if picked is not None:
                    self.pointPicked.emit(*picked)
            self._drag_mode = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ---- painting -----------------------------------------------------
    def paintEvent(self, event) -> None:
        import time

        t0 = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor("#0a1624"))
        bg.setColorAt(0.55, QColor("#0b1320"))
        bg.setColorAt(1.0, QColor("#070d16"))
        p.fillRect(self.rect(), QBrush(bg))

        self._paint_chrome(p, w, h)
        vol = self._volume
        if vol is None:
            p.setPen(QColor(TEXT))
            f = QFont(); f.setPointSize(13); f.setBold(True); p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter, "NO FRAME AT THIS TIME\nNo observation is displayed for a missing slot.")
            p.end()
            self.last_frame_ms = (time.perf_counter() - t0) * 1000.0
            self.frameRendered.emit(self.last_frame_ms)
            return

        self._rebuild_slice()
        rect = self._slice_rect()
        p.fillRect(rect, QColor("#040910"))

        # Unknown-space hatch behind the radar image.
        p.save()
        p.setClipRect(rect)
        pen = QPen(QColor(120, 145, 170, 22)); pen.setWidth(1)
        p.setPen(pen)
        step = 14
        y = rect.top() - rect.width()
        while y < rect.bottom():
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.left() + rect.width(), y + rect.width()))
            p.drawLine(QPointF(rect.left(), y + step), QPointF(rect.left() + rect.width(), y + step + rect.width()))
            y += step * 6
        p.restore()

        if self._rgba is not None:
            # slice_rgba stores row 0 at z_min (lowest height). Screen Y grows
            # downward, so flip vertically to match the 0-18 km axis.
            rgba = np.ascontiguousarray(self._rgba[::-1])
            nz, nx = rgba.shape[:2]
            img = QImage(rgba.data, nx, nz, nx * 4, QImage.Format_RGBA8888).copy()
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.drawImage(rect, img)

        # Slice border and label.
        p.setPen(QPen(QColor(AMBER), 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect)
        p.setPen(QColor(AMBER))
        small = QFont(); small.setPointSize(8); small.setBold(True); p.setFont(small)
        lon_axis = self._slice_axis == "lon"
        if lon_axis:
            lon0 = vol.lon_min + self._slice_fraction * (vol.lon_max - vol.lon_min)
            plane_txt = f"SLICE  {abs(lon0):.3f}°W   ·   NORTH–SOUTH VERTICAL PLANE"
        else:
            lat0 = slice_latitude(vol, self._slice_fraction)
            plane_txt = f"SLICE  {lat0:.3f}°N   ·   EAST–WEST VERTICAL PLANE"
        if self._threshold_dbz > -900.0:
            plane_txt += f"   ·   ≥ {self._threshold_dbz:g} dBZ"
        p.drawText(rect.left() + 8, rect.top() + 16, plane_txt)

        # Axes: height MSL and horizontal coordinate.
        axis = QFont(); axis.setPointSize(8); p.setFont(axis)
        p.setPen(QColor(MUTED))
        for i in range(7):
            km = 18.0 * i / 6.0
            yy = rect.bottom() - (i / 6.0) * rect.height()
            p.drawLine(QPointF(rect.left() - 5, yy), QPointF(rect.left(), yy))
            p.drawText(QRectF(8, yy - 9, rect.left() - 16, 18), Qt.AlignRight | Qt.AlignVCenter, f"{km:.0f} km")
        for i in range(5):
            xf = i / 4.0
            xx = rect.left() + xf * rect.width()
            p.drawLine(QPointF(xx, rect.bottom()), QPointF(xx, rect.bottom() + 5))
            if lon_axis:
                latv = vol.lat_min + xf * (vol.lat_max - vol.lat_min)
                p.drawText(QRectF(xx - 34, rect.bottom() + 7, 68, 16), Qt.AlignHCenter, f"{latv:.2f}°N")
            else:
                lonv = vol.lon_min + xf * (vol.lon_max - vol.lon_min)
                p.drawText(QRectF(xx - 34, rect.bottom() + 7, 68, 16), Qt.AlignHCenter, f"{abs(lonv):.2f}°W")
        p.drawText(QRectF(rect.left(), rect.bottom() + 24, rect.width(), 16), Qt.AlignHCenter,
                   "latitude, north →" if lon_axis else "longitude, east →")

        # Elevation slice lock line (horizontal plane marker).
        if self._elevation_km is not None:
            zf = (self._elevation_km - vol.z_min_km) / max(1e-6, vol.z_max_km - vol.z_min_km)
            zf = max(0.0, min(1.0, zf))
            ey = rect.bottom() - zf * rect.height()
            p.setPen(QPen(QColor(AMBER), 1.4, Qt.DashLine))
            p.drawLine(QPointF(rect.left(), ey), QPointF(rect.right(), ey))
            p.setPen(QColor(AMBER))
            p.drawText(QRectF(rect.right() - 170, ey - 16, 166, 14), Qt.AlignRight | Qt.AlignVCenter,
                       f"ELEVATION LOCK {self._elevation_km:.1f} km MSL")

        # Selected point marker.
        if self._selected is not None and self._selected[2] is not None:
            lat_s, lon_s, z_s = self._selected
            if lon_axis:
                xf = (lat_s - vol.lat_min) / max(1e-9, vol.lat_max - vol.lat_min)
                yf = (z_s - vol.z_min_km) / max(1e-9, vol.z_max_km - vol.z_min_km)
            else:
                xf, yf, _ = world_to_data_fracs(vol, lat_s, lon_s, z_s)
            px = rect.left() + xf * rect.width()
            py = rect.bottom() - yf * rect.height()
            if rect.contains(QPointF(px, py)):
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(AMBER), 2.0))
                p.drawEllipse(QPointF(px, py), 7, 7)
                p.drawLine(QPointF(px - 12, py), QPointF(px + 12, py))
                p.drawLine(QPointF(px, py - 12), QPointF(px, py + 12))

        if self._cinematic:
            self._paint_cinematic_clouds(p, rect)

        self._paint_legend(p, w, h)
        p.end()
        now_ts = time.perf_counter()
        self.last_frame_ms = (now_ts - t0) * 1000.0
        self._paint_samples.append(self.last_frame_ms)
        if self._last_frame_ts is not None and now_ts > self._last_frame_ts:
            self._frame_intervals.append(now_ts - self._last_frame_ts)
            recent = list(self._frame_intervals)[-12:]
            if recent:
                avg = sum(recent) / len(recent)
                self._fps = (1.0 / avg) if avg > 0 else 0.0
        self._last_frame_ts = now_ts
        self.frameRendered.emit(self.last_frame_ms)

    def _paint_chrome(self, p: QPainter, w: int, h: int) -> None:
        f = QFont(); f.setPointSize(9); f.setBold(True); p.setFont(f)
        p.setPen(QColor(AMBER))
        view = "CINEMATIC VIEW" if self._cinematic else "DATA VIEW"
        label = f"{self._mode_label}  ·  {view} (2D FALLBACK)"
        p.drawText(18, 28, label)
        f2 = QFont(); f2.setPointSize(8); p.setFont(f2)
        p.setPen(QColor(MUTED))
        vol = self._volume
        station = (vol.scan.station if vol is not None else "KTLX")
        p.drawText(18, 46, f"{station} reflectivity · dBZ · click the slice to inspect · drag the amber slice base to move it")

    def _paint_cinematic_clouds(self, p: QPainter, rect: QRectF) -> None:
        p.save()
        p.setClipRect(rect)
        p.setPen(Qt.NoPen)
        # Illustrative only: soft layered screen-space puffs, not measured cloud outlines.
        for cx, cy, rx, ry in (
            (0.18, 0.18, 120, 40), (0.34, 0.11, 100, 32), (0.62, 0.16, 130, 42),
            (0.82, 0.22, 90, 30), (0.48, 0.08, 80, 24),
        ):
            centre = QPointF(rect.left() + cx * rect.width(), rect.top() + cy * rect.height())
            for scale, alpha in ((1.0, 9), (0.84, 12), (0.66, 15), (0.48, 18), (0.32, 14)):
                p.setBrush(QColor(214, 224, 238, alpha))
                p.drawEllipse(centre, rx * scale, ry * scale)
        p.setPen(QColor(AMBER))
        f = QFont(); f.setPointSize(8); f.setBold(True); p.setFont(f)
        p.drawText(rect.left() + 10, rect.bottom() - 10, "ILLUSTRATIVE CLOUDS — NOT MEASURED")
        p.restore()

    def _paint_legend(self, p: QPainter, w: int, h: int) -> None:
        entries = legend_entries(False)
        x = w - 104
        top = max(72, h * 0.2)
        bar_h = min(250, h - top - 90)
        step_h = bar_h / len(entries)
        f = QFont(); f.setPointSize(8); f.setBold(True); p.setFont(f)
        p.setPen(QColor(TEXT))
        p.drawText(x - 8, top - 24, "Reflectivity")
        f2 = QFont(); f2.setPointSize(8); p.setFont(f2)
        p.setPen(QColor(MUTED))
        p.drawText(x - 8, top - 10, "dBZ")
        for i, (dbz, color) in enumerate(entries):
            y = top + bar_h - (i + 1) * step_h
            p.fillRect(QRectF(x, y, 16, step_h + 0.5), QColor(color))
            if dbz in (10, 25, 40, 55, 70):
                p.setPen(QColor(TEXT))
                p.drawText(x + 23, y + step_h + 1, str(dbz))
        p.setPen(QPen(QColor(255, 255, 255, 35), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(x, top, 16, bar_h))


__all__ = ["FallbackSliceWidget"]
