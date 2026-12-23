"""2D QPainter fallback for Storm Lab when OpenGL 3.3 is not available.

It uses the same public API and signals as VolumeRenderWidget, draws the real
vertical slice from the offline/live volume with the coverage mask intact, and
adds an obsidian viewport, range-ring baseplate inset, altitude ticks, cell
motion vectors/cones and lightning flash halos. Click-to-inspect and slice
dragging work exactly as in the GL view.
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
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from ..contracts import (
    DerivedVolume,
    LightningStrike,
    QUALITY_GATE,
    QUALITY_GRIDDED,
    QUALITY_NONE,
    StormCellTrack,
)
from ..radar.colormap import (
    PRODUCT_VELOCITY,
    colorbar_stops_for_product,
    legend_ticks_for_product,
    product_title_units,
    radar_product,
    velocity_to_rgb,
)
from ..radar.storm_cells import destination_point, format_cell_badge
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

OBSIDIAN = "#090d14"
PANEL = "#101722"
ACCENT = "#2dd4bf"
LIGHTNING = "#e0f2fe"


def _f(v: float) -> QPointF:
    return QPointF(float(v))


def _flash_intensity(strike: LightningStrike, decay_seconds: float = 0.45) -> float:
    try:
        age = max(0.0, float(strike.age_seconds))
    except (TypeError, ValueError):
        age = 999.0
    return float(math.exp(-age / max(1e-3, decay_seconds)))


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

    product = radar_product(volume)
    if product == PRODUCT_VELOCITY:
        rgb = velocity_to_rgb(dbz)
        rgba = np.zeros(dbz.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = rgb
        strength = np.clip(0.55 + np.abs(np.nan_to_num(dbz, nan=0.0)) / 70.0, 0.55, 1.0)
        alpha = np.where(quality == QUALITY_GATE, 0.94, np.where(quality == QUALITY_GRIDDED, 0.62, 0.0)) * strength
    else:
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
    # The dBZ threshold only applies to reflectivity; velocity is not a strength.
    if product != PRODUCT_VELOCITY and threshold_dbz is not None and threshold_dbz > -900.0:
        below = np.isfinite(dbz) & (dbz < float(threshold_dbz))
        rgba[below, 3] = 0
    return np.ascontiguousarray(rgba)


class FallbackSliceWidget(QWidget):
    """QPainter-only vertical slice with obsidian baseplate/tactical overlays."""

    pointPicked = Signal(float, float, float)
    frameRendered = Signal(float)
    rendererFailed = Signal(str)
    sliceFractionChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 160)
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
        # Severe-tactical overlays (shared API with VolumeRenderWidget).
        self._storm_cells: list[StormCellTrack] = []
        self._lightning_strikes: list[LightningStrike] = []
        self._lightning_flashes: list[tuple[float, float, float]] = []
        self._show_cells = True
        self._show_lightning = True
        self._rhi_clip = False
        # Clipping box, dual-field, RHI transect and adaptive state (v0.3).
        self._clip_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._clip_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self._dual_field = "off"
        self._dual_volume: DerivedVolume | None = None
        self._dual_mix = 0.65
        self._rhi_transect = None
        self._rhi_slice = None
        self._interactive = False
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
            "cells": len(self._storm_cells),
            "lightning": len(self._lightning_strikes),
        }

    def set_cinematic(self, enabled: bool) -> None:
        self._cinematic = bool(enabled)
        self._rgba_key = None
        self._rebuild_slice()
        self.update()

    def cinematic(self) -> bool:
        return self._cinematic

    def set_storm_cells(self, cells: list[StormCellTrack] | None) -> None:
        self._storm_cells = list(cells or [])
        self.update()

    def storm_cells(self) -> list[StormCellTrack]:
        return list(self._storm_cells)

    def set_lightning_strikes(self, strikes: list[LightningStrike] | None) -> None:
        self._lightning_strikes = list(strikes or [])
        self.update()

    def set_lightning_flashes(self, flashes: list[tuple[float, float, float]] | None) -> None:
        clean: list[tuple[float, float, float]] = []
        for item in flashes or []:
            try:
                clean.append((float(item[0]), float(item[1]), float(item[2])))
            except (TypeError, ValueError, IndexError):
                continue
        self._lightning_flashes = clean[:8]
        self.update()

    def lightning_strikes(self) -> list[LightningStrike]:
        return list(self._lightning_strikes)

    def set_show_lightning(self, enabled: bool) -> None:
        self._show_lightning = bool(enabled)
        self.update()

    def show_lightning(self) -> bool:
        return self._show_lightning

    def set_show_cell_cones(self, enabled: bool) -> None:
        self._show_cells = bool(enabled)
        self.update()

    def show_cell_cones(self) -> bool:
        return self._show_cells

    def set_rhi_clip(self, enabled: bool) -> None:
        self._rhi_clip = bool(enabled)
        self.update()

    def rhi_clip(self) -> bool:
        return self._rhi_clip

    # ---- clipping planes, dual field, RHI sync, adaptive budget ------
    def _normalize_clip(self, value, current: np.ndarray) -> np.ndarray:
        if value is None:
            return current
        try:
            if isinstance(value, (tuple, list)) and len(value) == 2:
                lo, hi = float(value[0]), float(value[1])
            else:
                lo, hi = 0.0, float(value)
        except (TypeError, ValueError):
            return current
        if lo > hi:
            lo, hi = hi, lo
        lo = max(0.0, min(1.0, lo))
        hi = max(0.0, min(1.0, hi))
        if hi - lo < 0.01:
            hi = min(1.0, lo + 0.01)
        return np.array([lo, hi], dtype=np.float32)

    def set_clip_planes(self, x=None, y=None, z=None, *, reset: bool = False) -> None:
        if reset:
            self._clip_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            self._clip_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        else:
            for axis, val in ((0, x), (1, y), (2, z)):
                cur = np.array([self._clip_min[axis], self._clip_max[axis]], dtype=np.float32)
                if val is not None:
                    new = self._normalize_clip(val, cur)
                    self._clip_min[axis], self._clip_max[axis] = float(new[0]), float(new[1])
        self._rgba_key = None
        self._rebuild_slice()
        self.update()

    def clip_planes(self) -> dict[str, tuple[float, float]]:
        return {
            "x": (float(self._clip_min[0]), float(self._clip_max[0])),
            "y": (float(self._clip_min[1]), float(self._clip_max[1])),
            "z": (float(self._clip_min[2]), float(self._clip_max[2])),
        }

    def set_dual_field(self, field: str = "off", volume: DerivedVolume | None = None, *,
                       mix: float | None = None) -> None:
        key = str(field or "off").strip().lower()
        if key in {"srv", "vel", "velocity"}:
            key = "velocity"
        elif key in {"correlation", "correlation_coefficient"}:
            key = "cc"
        elif key not in {"off", "shear", "cc"}:
            key = "off"
        self._dual_field = key
        self._dual_volume = volume
        if mix is not None:
            try:
                self._dual_mix = max(0.0, min(1.0, float(mix)))
            except (TypeError, ValueError):
                pass
        self._rgba_key = None
        self._rebuild_slice()
        self.update()

    def dual_field(self) -> str:
        return self._dual_field

    def dual_volume(self) -> DerivedVolume | None:
        return self._dual_volume

    def set_rhi_transect(self, transect, slice_data=None) -> None:
        self._rhi_transect = transect
        self._rhi_slice = slice_data
        self._rgba_key = None
        if transect is not None and bool(getattr(transect, "active", True)):
            self._rhi_clip = True
        self._rebuild_slice()
        self.update()

    def rhi_transect(self):
        return self._rhi_transect

    def rhi_slice(self):
        return self._rhi_slice

    def set_interactive(self, active: bool) -> None:
        self._interactive = bool(active)
        self.update()

    def adaptive_step_budget(self, *, interactive: bool | None = None) -> float:
        inter = self._interactive if interactive is None else bool(interactive)
        return 96.0 if inter else 128.0

    def render_scale(self) -> float:
        return 1.0

    def preset_view(self, name: str) -> None:
        presets = {
            "orbit": CameraState(-38.0, 24.0, 1.0),
            "perspective": CameraState(-38.0, 24.0, 1.0),
            "overhead": CameraState(0.0, 82.0, 1.0),
            "north": CameraState(0.0, 20.0, 1.0),
            "west": CameraState(-90.0, 20.0, 1.0),
            "side": CameraState(-80.0, 6.0, 1.0),
            "vertical": CameraState(0.0, 7.0, 1.0),
            "vertical_cross_section": CameraState(0.0, 7.0, 1.0),
        }
        key = str(name).lower()
        self._camera = presets.get(key, presets["orbit"]).copy()
        if key in {"vertical", "vertical_cross_section"}:
            self._rhi_clip = True
        self.update()

    def reset_view(self) -> None:
        self.preset_view("perspective")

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

    def _rhi_slice_rgba(self) -> np.ndarray | None:
        sl = self._rhi_slice
        if sl is None:
            return None
        vals = getattr(sl, "values", None)
        if not vals:
            return None
        try:
            arr = np.array([[np.nan if v is None else float(v) for v in row] for row in vals], dtype=np.float32)
        except (TypeError, ValueError):
            return None
        if arr.ndim != 2 or arr.size == 0:
            return None
        product = str(getattr(sl, "product", "REF") or "REF").upper()
        from ..radar.colormap import dbz_to_rgb

        mask = np.isfinite(arr)
        rgb = velocity_to_rgb(np.nan_to_num(arr, nan=0.0)) if product in {"VEL", "SRV"} else dbz_to_rgb(np.nan_to_num(arr, nan=-30.0), accessible=False)
        rgba = np.zeros(arr.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.where(mask, 235, 0).astype(np.uint8)
        return rgba

    def _tint_slice(self, vol: DerivedVolume, shape: tuple[int, int]) -> np.ndarray | None:
        if self._dual_field == "off":
            return None
        src = None
        if self._dual_volume is not None:
            full = np.asarray(self._dual_volume.dbz, dtype=np.float32)
        elif self._dual_field == "velocity":
            raw = getattr(vol, "velocity", None)
            if raw is None and radar_product(vol) == PRODUCT_VELOCITY:
                raw = vol.dbz
            full = None if raw is None else np.asarray(raw, dtype=np.float32)
        elif self._dual_field == "cc":
            raw = getattr(vol, "cc", None)
            full = None if raw is None else np.asarray(raw, dtype=np.float32)
        else:
            raw = getattr(vol, "velocity", None)
            if raw is None and radar_product(vol) == PRODUCT_VELOCITY:
                raw = vol.dbz
            if raw is None:
                full = None
            else:
                arr = np.asarray(raw, dtype=np.float32)
                clean = np.nan_to_num(arr, nan=0.0)
                full = np.hypot(np.gradient(clean, axis=2), np.gradient(clean, axis=1)).astype(np.float32) * 6.0
        if full is None or full.shape != (vol.nz, vol.ny, vol.nx):
            return None
        if self._slice_axis == "lon":
            ix = int(round(clamp_slice_fraction(self._slice_fraction) * (vol.nx - 1)))
            src = full[:, :, ix]
        else:
            iy = int(round(clamp_slice_fraction(self._slice_fraction) * (vol.ny - 1)))
            src = full[:, iy, :]
        if src.shape != shape:
            return None
        mask = np.isfinite(src)
        if self._dual_field == "cc":
            cc = np.clip(src, 0.4, 1.05)
            t = (cc - 0.4) / 0.65
            rgb = np.stack([np.clip(1.6 - 1.6 * t, 0, 1), np.clip(0.35 + 1.3 * t, 0, 1),
                            np.clip(1.6 * t - 0.2, 0, 1)], axis=-1) * 255.0
        elif self._dual_field == "velocity":
            rgb = velocity_to_rgb(np.nan_to_num(src, nan=0.0))
        else:
            from ..radar.colormap import dbz_to_rgb

            rgb = dbz_to_rgb(np.nan_to_num(src, nan=0.0), accessible=False)
        rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0, 255)
        rgb[~mask] = 0.0
        return rgb

    def _apply_clip_and_tint(self, rgba: np.ndarray, vol: DerivedVolume) -> np.ndarray:
        rgba = np.array(rgba, copy=True)
        nz, nx = rgba.shape[:2]
        # Axis-aligned clipping box in box-fraction coordinates.
        cols = np.linspace(0.0, 1.0, max(1, nx), dtype=np.float32)
        rows = np.linspace(0.0, 1.0, max(1, nz), dtype=np.float32)
        if self._slice_axis == "lon":
            # Horizontal axis is north (z); vertical is height (y); east (x) fixed.
            x_frac = clamp_slice_fraction(self._slice_fraction)
            if not (self._clip_min[0] <= x_frac <= self._clip_max[0]):
                rgba[..., 3] = 0
            col_lo, col_hi = float(self._clip_min[2]), float(self._clip_max[2])
            fixed_ok = self._clip_min[0] <= x_frac <= self._clip_max[0]
            if not fixed_ok:
                rgba[..., 3] = 0
        else:
            col_lo, col_hi = float(self._clip_min[0]), float(self._clip_max[0])
            z_frac = clamp_slice_fraction(self._slice_fraction)
            if not (self._clip_min[2] <= z_frac <= self._clip_max[2]):
                rgba[..., 3] = 0
        row_lo, row_hi = float(self._clip_min[1]), float(self._clip_max[1])
        keep_cols = (cols >= col_lo - 1e-6) & (cols <= col_hi + 1e-6)
        keep_rows = (rows >= row_lo - 1e-6) & (rows <= row_hi + 1e-6)
        keep = keep_rows[:, None] & keep_cols[None, :]
        rgba[~keep, 3] = 0
        tint = self._tint_slice(vol, (nz, nx))
        if tint is not None:
            m = self._dual_mix
            base = rgba[..., :3].astype(np.float32)
            lum = (base[..., 0] * 0.2126 + base[..., 1] * 0.7152 + base[..., 2] * 0.0722) / 255.0
            weight = (0.55 + 0.85 * np.clip((lum - 0.05) / 0.70, 0.0, 1.0))[..., None]
            tinted = np.clip(tint * weight, 0, 255)
            where = (rgba[..., 3] > 0) & (tint.sum(axis=-1) > 0)
            blended = base * (1.0 - m) + tinted * m
            rgba[..., :3] = np.where(where[..., None], blended, base).astype(np.uint8)
        return np.ascontiguousarray(rgba)

    def _rebuild_slice(self) -> None:
        vol = self._volume
        if vol is None:
            self._rgba = None
            self._rgba_key = None
            return
        rhi_active = (self._rhi_transect is not None and bool(getattr(self._rhi_transect, "active", True))
                      and self._rhi_slice is not None)
        if rhi_active:
            key = (vol.frame_id, "rhi", id(self._rhi_slice), self._dual_field, float(self._dual_mix),
                   tuple(float(v) for v in self._clip_min), tuple(float(v) for v in self._clip_max))
            if key == self._rgba_key and self._rgba is not None:
                return
            rhi = self._rhi_slice_rgba()
            if rhi is not None:
                self._rgba = self._apply_clip_and_tint(rhi, vol)
                self._rgba_key = key
                return
        base_key = (vol.frame_id, self._slice_axis, round(self._slice_fraction, 6), self._cinematic,
                    round(self._threshold_dbz, 3), self._dual_field, float(self._dual_mix),
                    tuple(float(v) for v in self._clip_min), tuple(float(v) for v in self._clip_max))
        if base_key == self._rgba_key and self._rgba is not None:
            return
        if self._slice_axis == "lat" and self._threshold_dbz <= -900.0:
            rgba = slice_rgba(vol, self._slice_fraction, cinematic=self._cinematic)
        else:
            rgba = slice_rgba_axis(vol, self._slice_fraction, axis=self._slice_axis,
                                   cinematic=self._cinematic, threshold_dbz=self._threshold_dbz)
        self._rgba = self._apply_clip_and_tint(rgba, vol)
        self._rgba_key = base_key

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

    # ---- tactical overlays -------------------------------------------
    def _geo_to_screen(self, lat: float, lon: float, rect: QRectF, *, z_km: float | None = None) -> QPointF | None:
        vol = self._volume
        if vol is None:
            return None
        if self._slice_axis == "lon":
            xf = (float(lat) - vol.lat_min) / max(1e-9, vol.lat_max - vol.lat_min)
            zf = 0.0
        else:
            xf = (float(lon) - vol.lon_min) / max(1e-9, vol.lon_max - vol.lon_min)
            zf = 0.0
        if not (-0.05 <= xf <= 1.05):
            return None
        z_val = vol.z_min_km if z_km is None else float(z_km)
        yf = (z_val - vol.z_min_km) / max(1e-9, vol.z_max_km - vol.z_min_km)
        return QPointF(rect.left() + xf * rect.width(), rect.bottom() - max(0.0, min(1.0, yf)) * rect.height())

    def _paint_tactical_overlays(self, p: QPainter, rect: QRectF) -> None:
        vol = self._volume
        if vol is None:
            return
        w, h = self.width(), self.height()
        # Plan-view range-ring baseplate mini inset with cells and lightning.
        inset_r = 58.0
        centre = QPointF(w - 182.0, 112.0)
        if w > 640:
            p.save()
            p.setPen(QPen(QColor(45, 212, 191, 70), 1.0))
            p.setBrush(QColor(10, 17, 26, 185))
            p.drawEllipse(centre, inset_r, inset_r)
            for frac in (1 / 3, 2 / 3, 1.0):
                p.setPen(QPen(QColor(45, 212, 191, 55), 1.0))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(centre, inset_r * frac, inset_r * frac)
            p.setPen(QPen(QColor(148, 178, 212, 38), 1.0))
            for ang in range(0, 360, 30):
                rad = math.radians(ang)
                p.drawLine(centre, QPointF(centre.x() + inset_r * math.sin(rad), centre.y() - inset_r * math.cos(rad)))
            # Plot helper: lat/lon relative to volume bounds into the disc.
            def plot(lat: float, lon: float, *, offset_x: float = 0.0, offset_y: float = 0.0) -> QPointF:
                fx = (float(lon) - vol.lon_min) / max(1e-9, vol.lon_max - vol.lon_min) * 2.0 - 1.0
                fy = (float(lat) - vol.lat_min) / max(1e-9, vol.lat_max - vol.lat_min) * 2.0 - 1.0
                return QPointF(centre.x() + fx * inset_r * 0.88 + offset_x, centre.y() - fy * inset_r * 0.88 + offset_y)

            if self._show_cells:
                for cell in self._storm_cells:
                    cone = list(getattr(cell, "cone_polygon", []) or [])
                    if len(cone) >= 3:
                        poly = QPolygonF([plot(la, lo) for la, lo in cone])
                        p.setPen(QPen(QColor(45, 212, 191, 120), 1.0, Qt.DashLine))
                        p.setBrush(QColor(45, 212, 191, 32))
                        p.drawPolygon(poly)
                    cpt = plot(cell.centroid_lat, cell.centroid_lon)
                    if float(cell.speed_mph or 0.0) > 0.5:
                        end_lat, end_lon = destination_point(
                            cell.centroid_lat, cell.centroid_lon,
                            float(cell.heading_deg or 0.0),
                            min(30.0, max(5.0, float(cell.speed_mph) * 0.9)),
                        )
                        p.setPen(QPen(QColor(45, 212, 191, 220), 1.6))
                        p.drawLine(cpt, plot(end_lat, end_lon))
                    p.setPen(QPen(QColor(9, 13, 20), 1.0))
                    p.setBrush(QColor(245, 158, 11, 235))
                    p.drawEllipse(cpt, 3.4, 3.4)
            if self._show_lightning:
                now_t = time.monotonic()
                for lat, lon, inten in self._lightning_flashes[:8]:
                    pt = plot(lat, lon)
                    alpha = int(max(0, min(255, 235 * float(inten))))
                    pulse = 0.7 + 0.3 * math.sin(now_t * 18.0)
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor(56, 189, 248, int(alpha * 0.6)), 1.2))
                    p.drawEllipse(pt, 3.0 + 5.0 * (1.0 - float(inten)) * pulse, 3.0 + 5.0 * (1.0 - float(inten)) * pulse)
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(224, 242, 254, min(255, alpha + 20)))
                    p.drawEllipse(pt, 1.8, 1.8)
                for strike in self._lightning_strikes[-24:]:
                    inten = _flash_intensity(strike)
                    if inten <= 0.04:
                        continue
                    pt = plot(strike.lat, strike.lon)
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(56, 189, 248, int(200 * inten)))
                    p.drawEllipse(pt, 1.6 + 1.4 * inten, 1.6 + 1.4 * inten)
            p.setPen(QColor(MUTED))
            f = QFont(); f.setPointSize(7); f.setBold(True); p.setFont(f)
            p.drawText(QRectF(centre.x() - inset_r, centre.y() + inset_r + 2, inset_r * 2, 14),
                       Qt.AlignHCenter, "BASE REFLECTIVITY PLATE · 25/50/75 NM")
            p.restore()

        # Cell badges and cones projected onto the slice base.
        if self._show_cells:
            for cell in self._storm_cells:
                base = self._geo_to_screen(cell.centroid_lat, cell.centroid_lon, rect)
                if base is None:
                    continue
                if len(getattr(cell, "cone_polygon", []) or []) >= 3:
                    pts = [self._geo_to_screen(la, lo, rect) for la, lo in cell.cone_polygon]
                    pts = [q for q in pts if q is not None]
                    if len(pts) >= 3:
                        p.setPen(QPen(QColor(45, 212, 191, 100), 1.0, Qt.DashLine))
                        p.setBrush(QColor(45, 212, 191, 24))
                        p.drawPolygon(QPolygonF(pts))
                p.setPen(QPen(QColor(9, 13, 20), 1.2))
                p.setBrush(QColor(245, 158, 11, 230))
                p.drawEllipse(base, 3.8, 3.8)
                badge = format_cell_badge(cell)
                f = QFont(); f.setPointSize(7); f.setBold(True); p.setFont(f)
                fm = p.fontMetrics()
                bw = fm.horizontalAdvance(badge) + 10
                brect = QRectF(max(rect.left(), min(rect.right() - bw, base.x() - bw / 2)),
                               max(rect.top() + 4, base.y() - 24), bw, 17)
                p.setPen(QPen(QColor(45, 212, 191, 110), 1.0))
                p.setBrush(QColor(10, 18, 28, 205))
                p.drawRoundedRect(brect, 4.0, 4.0)
                p.setPen(QColor(TEXT))
                p.drawText(brect, Qt.AlignCenter, badge)

        # Lightning halos / bolts on the slice.
        if self._show_lightning:
            now_t = time.monotonic()
            flashes = list(self._lightning_flashes[:8])
            for strike in self._lightning_strikes[-16:]:
                inten = _flash_intensity(strike)
                if inten > 0.05:
                    flashes.append((strike.lat, strike.lon, inten))
            for lat, lon, inten in flashes[:12]:
                pt = self._geo_to_screen(lat, lon, rect)
                if pt is None or inten <= 0.02:
                    continue
                alpha = int(max(0, min(255, 235 * float(inten))))
                pulse = 0.75 + 0.25 * math.sin(now_t * 18.0)
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(56, 189, 248, int(alpha * 0.6)), 1.3))
                p.drawEllipse(pt, 4.0 + 9.0 * (1.0 - float(inten)) * pulse, 4.0 + 9.0 * (1.0 - float(inten)) * pulse)
                p.setPen(QPen(QColor(224, 242, 254, alpha), 1.4))
                p.drawLine(pt, QPointF(pt.x(), pt.y() - 16.0 - 30.0 * float(inten)))
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(224, 242, 254, min(255, alpha + 20)))
                p.drawEllipse(pt, 2.2, 2.2)

    # ---- painting -----------------------------------------------------
    def paintEvent(self, event) -> None:
        t0 = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = self.width(), self.height()
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor("#0c1420"))
        bg.setColorAt(0.55, QColor("#080e17"))
        bg.setColorAt(1.0, QColor(OBSIDIAN))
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
        p.fillRect(rect, QColor("#050a11"))

        # Unknown-space hatch behind the radar image.
        p.save()
        p.setClipRect(rect)
        pen = QPen(QColor(120, 145, 170, 20)); pen.setWidth(1)
        p.setPen(pen)
        step = 14
        y = rect.top() - rect.width()
        while y < rect.bottom():
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.left() + rect.width(), y + rect.width()))
            p.drawLine(QPointF(rect.left(), y + step), QPointF(rect.left() + rect.width(), y + step + rect.width()))
            y += step * 6
        p.restore()

        if self._rgba is not None:
            rgba = np.ascontiguousarray(self._rgba[::-1])
            nz, nx = rgba.shape[:2]
            img = QImage(rgba.data, nx, nz, nx * 4, QImage.Format_RGBA8888).copy()
            p.setRenderHint(QPainter.SmoothPixmapTransform, True)
            p.drawImage(rect, img)

        # RHI cross-section panel frame with glowing amber/red rim.
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(245, 158, 11, 70), 4.0))
        p.drawRect(rect)
        p.setPen(QPen(QColor(AMBER), 1.6))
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
        if self._threshold_dbz > -900.0 and radar_product(vol) != PRODUCT_VELOCITY:
            plane_txt += f"   ·   ≥ {self._threshold_dbz:g} dBZ"
        p.drawText(rect.left() + 8, rect.top() + 16, plane_txt)
        if self._rhi_clip:
            p.setPen(QColor(ACCENT))
            p.drawText(rect.right() - 170, rect.top() + 16, "RHI CUT-PLANE ACTIVE")

        # Axes: height MSL and horizontal coordinate with 5 km MSL ticks.
        axis = QFont(); axis.setPointSize(8); p.setFont(axis)
        p.setPen(QColor(MUTED))
        z_span = max(1e-6, vol.z_max_km - vol.z_min_km)
        for km in (0.0, 5.0, 10.0, 15.0):
            if km > vol.z_max_km + 0.5:
                continue
            yf = max(0.0, min(1.0, (km - vol.z_min_km) / z_span))
            yy = rect.bottom() - yf * rect.height()
            p.setPen(QPen(QColor(148, 178, 212, 70), 1.0, Qt.DotLine))
            p.drawLine(QPointF(rect.left(), yy), QPointF(rect.right(), yy))
            p.setPen(QColor(MUTED))
            p.drawLine(QPointF(rect.left() - 5, yy), QPointF(rect.left(), yy))
            p.drawText(QRectF(8, yy - 9, rect.left() - 16, 18), Qt.AlignRight | Qt.AlignVCenter, f"{int(km)} km")
        for i in range(5):
            xf = i / 4.0
            xx = rect.left() + xf * rect.width()
            p.setPen(QColor(MUTED))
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
            zf = (self._elevation_km - vol.z_min_km) / z_span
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
                yf = (z_s - vol.z_min_km) / z_span
            else:
                xf, yf, _ = world_to_data_fracs(vol, lat_s, lon_s, z_s)
            px = rect.left() + xf * rect.width()
            py = rect.bottom() - yf * rect.height()
            if rect.contains(QPointF(px, py)):
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(ACCENT), 2.0))
                p.drawEllipse(QPointF(px, py), 7, 7)
                p.drawLine(QPointF(px - 12, py), QPointF(px + 12, py))
                p.drawLine(QPointF(px, py - 12), QPointF(px, py + 12))

        if self._cinematic:
            self._paint_cinematic_clouds(p, rect)

        self._paint_tactical_overlays(p, rect)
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
        p.setPen(QColor(ACCENT))
        view = "CINEMATIC VIEW" if self._cinematic else "DATA VIEW"
        label = f"{self._mode_label}  ·  {view} (2D FALLBACK)"
        p.drawText(18, 28, label)
        f2 = QFont(); f2.setPointSize(8); p.setFont(f2)
        p.setPen(QColor(MUTED))
        vol = self._volume
        station = (vol.scan.station if vol is not None else "KTLX")
        product = radar_product(vol)
        title, units = product_title_units(product)
        p.drawText(18, 46, f"{station} {title.lower()} · {units} · click the slice to inspect · drag the amber slice base to move it")
        # Top status chips for lightning and tracked cells.
        chips: list[tuple[str, str]] = []
        if self._show_lightning and self._lightning_strikes:
            chips.append((f"LTG {len(self._lightning_strikes)} STRIKES", LIGHTNING))
        if self._show_cells and self._storm_cells:
            chips.append((f"{len(self._storm_cells)} TRACKED CELLS", ACCENT))
        x = w - 20.0
        cf = QFont(); cf.setPointSize(7); cf.setBold(True); p.setFont(cf)
        fm = p.fontMetrics()
        for text, color in reversed(chips):
            tw = fm.horizontalAdvance(text) + 14
            x -= tw
            p.setPen(QPen(QColor(color), 1.0))
            p.setBrush(QColor(10, 18, 28, 190))
            p.drawRoundedRect(QRectF(x, 10, tw, 17), 8, 8)
            p.setPen(QColor(color))
            p.drawText(QRectF(x, 10, tw, 17), Qt.AlignCenter, text)
            x -= 6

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
        # Product-aware vertical colorbar: dBZ reflectivity or m/s base velocity.
        product = radar_product(self._volume)
        title, units = product_title_units(product)
        stops = colorbar_stops_for_product(product)
        bar_top = max(76.0, h * 0.2)
        bar_h = max(80.0, min(260.0, h - bar_top - 80.0))
        x = w - 80.0
        f = QFont(); f.setPointSize(8); f.setBold(True); p.setFont(f)
        p.setPen(QColor(TEXT))
        p.drawText(int(x - 10), int(bar_top - 24), title)
        f2 = QFont(); f2.setPointSize(8); p.setFont(f2)
        p.setPen(QColor(MUTED))
        p.drawText(int(x - 10), int(bar_top - 10), units)
        grad = QLinearGradient(0, bar_top, 0, bar_top + bar_h)
        lo_val, hi_val = stops[0][0], stops[-1][0]
        for value, hex_color in stops:
            t = 1.0 - (value - lo_val) / max(1e-6, hi_val - lo_val)
            grad.setColorAt(max(0.0, min(1.0, t)), QColor(hex_color))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(QRectF(x, bar_top, 14.0, bar_h), 2.0, 2.0)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(148, 178, 212, 80), 1.0))
        p.drawRoundedRect(QRectF(x, bar_top, 14.0, bar_h), 2.0, 2.0)
        p.setPen(QColor(TEXT))
        for tick in legend_ticks_for_product(product):
            t = 1.0 - (tick - lo_val) / max(1e-6, hi_val - lo_val)
            yy = bar_top + max(0.0, min(1.0, t)) * bar_h
            p.drawText(int(x + 20), int(yy + 3), str(tick))


__all__ = ["FallbackSliceWidget", "slice_rgba_axis"]
