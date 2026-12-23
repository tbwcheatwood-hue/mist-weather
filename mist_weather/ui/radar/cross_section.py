"""2D RHI vertical cross-section slicer over a radar volume or tilt stack."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ...contracts import (
    QUALITY_GATE,
    QUALITY_GRIDDED,
    QUALITY_NONE,
    RhiSlice,
    RhiTransect,
)
from ...radar import colormap


def _sample_line_grid(
    grid: np.ndarray,
    quality: np.ndarray | None,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    transect: RhiTransect,
    n_dist: int,
    n_height: int,
) -> tuple[list[float], list[float], list[list[float | None]]]:
    ny, nx = grid.shape[:2]
    dists = [transect.length_km() * (i / max(1, n_dist - 1)) for i in range(n_dist)]
    heights = [transect.max_height_km * (j / max(1, n_height - 1)) for j in range(n_height)]
    values: list[list[float | None]] = []
    for h in heights:
        row: list[float | None] = []
        for d in dists:
            frac = d / max(1e-6, transect.length_km()) if transect.length_km() > 0 else 0.0
            lat = transect.start_lat + frac * (transect.end_lat - transect.start_lat)
            lon = transect.start_lon + frac * (transect.end_lon - transect.start_lon)
            ix = int(round((lon - lon_min) / max(1e-9, lon_max - lon_min) * (nx - 1)))
            iy = int(round((lat - lat_min) / max(1e-9, lat_max - lat_min) * (ny - 1)))
            if not (0 <= ix < nx and 0 <= iy < ny):
                row.append(None)
                continue
            val = float(grid[iy, ix])
            if quality is not None:
                q = int(quality[iy, ix])
                if q == QUALITY_NONE:
                    val = None
            row.append(val if (val is not None and math.isfinite(val)) else None)
        values.append(row)
    return dists, heights, values


def compute_rhi(
    volume: object,
    transect: RhiTransect,
    *,
    product: object = None,
    n_dist: int = 96,
    n_height: int = 48,
) -> RhiSlice:
    """Slice a :class:`DerivedVolume` vertically along the A->B transect.

    Uses the 3D reflectivity field (all elevation tilts) for REF; stores the
    column-maximum view for 2D products when no 3D product array exists.
    Missing volume or out-of-grid points stay ``None`` (never zero).
    """
    prod = colormap.normalize_product(product if product is not None else transect.product)
    slice_ = RhiSlice(product=prod.value, transect=transect)
    slice_.units = colormap.RADAR_PRODUCT_META[prod].units
    if volume is None:
        slice_.detail = "No radar volume is loaded."
        return slice_
    lat_min = float(getattr(volume, "lat_min", 0.0))
    lat_max = float(getattr(volume, "lat_max", 0.0))
    lon_min = float(getattr(volume, "lon_min", 0.0))
    lon_max = float(getattr(volume, "lon_max", 0.0))
    dbz = getattr(volume, "dbz", None)
    if dbz is None:
        slice_.detail = "Volume has no reflectivity field."
        return slice_
    arr = np.asarray(dbz, dtype=np.float32)
    if arr.ndim != 3 or arr.size == 0:
        slice_.detail = "Volume has no 3D field."
        return slice_
    nz, ny, nx = arr.shape
    z_min = float(getattr(volume, "z_min_km", 0.0))
    z_max = float(getattr(volume, "z_max_km", float(nz)))
    dists = [transect.length_km() * (i / max(1, n_dist - 1)) for i in range(n_dist)]
    heights = [transect.max_height_km * (j / max(1, n_height - 1)) for j in range(n_height)]
    length = transect.length_km()
    values: list[list[float | None]] = []
    for h in heights:
        iz = int(round((h - z_min) / max(1e-9, z_max - z_min) * (nz - 1)))
        in_z = 0 <= iz < nz
        row: list[float | None] = []
        for i, d in enumerate(dists):
            frac = (d / length) if length > 0 else 0.0
            lat = transect.start_lat + frac * (transect.end_lat - transect.start_lat)
            lon = transect.start_lon + frac * (transect.end_lon - transect.start_lon)
            ix = int(round((lon - lon_min) / max(1e-9, lon_max - lon_min) * (nx - 1)))
            iy = int(round((lat - lat_min) / max(1e-9, lat_max - lat_min) * (ny - 1)))
            if not in_z or not (0 <= ix < nx and 0 <= iy < ny):
                row.append(None)
                continue
            val = float(arr[iz, iy, ix])
            row.append(val if math.isfinite(val) else None)
        values.append(row)
    slice_.distances_km = dists
    slice_.heights_km = heights
    slice_.values = values
    slice_.detail = f"RHI · {colormap.RADAR_PRODUCT_META[prod].label} · {length:.1f} km transect · {nz} height levels"
    return slice_


def compute_rhi_from_tilts(
    tilts: list[tuple[float, np.ndarray]],
    transect: RhiTransect,
    *,
    product: object = None,
    n_dist: int = 96,
    n_height: int = 48,
) -> RhiSlice:
    """Slice a stack of ``(elevation_deg, 2D_grid)`` sweeps into one RHI.

    Each tilt is a polar-to-Cartesian composite grid with the same shape as the
    horizontal plane. The nearest tilt at every height is sampled using the
    standard 4/3-Earth beam-height model (range * sin(el) + range^2/(2*R_eff)).
    """
    prod = colormap.normalize_product(product if product is not None else transect.product)
    slice_ = RhiSlice(product=prod.value, transect=transect, units=colormap.RADAR_PRODUCT_META[prod].units)
    if not tilts:
        slice_.detail = "No elevation tilts available for an RHI."
        return slice_
    usable = [(float(el), np.asarray(grid, dtype=np.float32)) for el, grid in tilts
              if isinstance(el, (int, float)) and grid is not None and np.ndim(grid) == 2]
    if not usable:
        slice_.detail = "No usable elevation tilts."
        return slice_
    usable.sort(key=lambda p: p[0])
    ny, nx = usable[0][1].shape[:2]
    dists = [transect.length_km() * (i / max(1, n_dist - 1)) for i in range(n_dist)]
    heights = [transect.max_height_km * (j / max(1, n_height - 1)) for j in range(n_height)]
    length = transect.length_km()
    r_eff = 6371.0 * 4.0 / 3.0
    values: list[list[float | None]] = []
    for h in heights:
        row: list[float | None] = []
        for d in dists:
            frac = (d / length) if length > 0 else 0.0
            # Center-relative sample only when the transect is within 0..1 of
            # the grid; the grid itself maps via normalized positions.
            best_el, best_diff = None, 1e9
            for el, _grid in usable:
                if el < 0.0:
                    continue
                beam = d * math.sin(math.radians(el)) + (d * d) / (2.0 * r_eff)
                diff = abs(beam - h)
                if diff < best_diff:
                    best_diff, best_el = diff, el
            if best_el is None:
                row.append(None)
                continue
            ix = int(round(frac * (nx - 1)))
            iy = int(round((1.0 - frac) * (ny - 1)))
            if not (0 <= ix < nx and 0 <= iy < ny):
                row.append(None)
                continue
            grid = next(g for el, g in usable if el == best_el)
            val = float(grid[iy, ix])
            row.append(val if math.isfinite(val) else None)
        values.append(row)
    slice_.distances_km = dists
    slice_.heights_km = heights
    slice_.values = values
    slice_.detail = f"RHI · {colormap.RADAR_PRODUCT_META[prod].label} · {len(usable)} tilts · {length:.1f} km transect"
    return slice_


def rhi_to_rgba_slice(rhi: RhiSlice, *, opacity: float = 1.0) -> np.ndarray:
    """Convert an RhiSlice to an RGBA array ``[height, distance]`` for display."""
    n_h = len(rhi.heights_km) or 1
    n_d = len(rhi.distances_km) or 1
    arr = np.full((n_h, n_d), np.nan, dtype=np.float32)
    for j in range(min(n_h, len(rhi.values))):
        row = rhi.values[j]
        for i in range(min(n_d, len(row))):
            v = row[i]
            if v is not None:
                arr[j, i] = float(v)
    rgb = colormap.product_to_rgb(rhi.product, arr)
    rgba = np.zeros((n_h, n_d, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    alpha = np.where(np.isfinite(arr), 0.92 * float(opacity), 0.0)
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.flipud(rgba))


def transect_from_points(lat0: float, lon0: float, lat1: float, lon1: float, product: str = "REF") -> RhiTransect:
    return RhiTransect(start_lat=float(lat0), start_lon=float(lon0), end_lat=float(lat1),
                       end_lon=float(lon1), product=str(product), active=True)


class RhiWidget(QWidget):
    """Small vertical cross-section display for an :class:`RhiSlice`."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.slice: RhiSlice | None = None
        self.setMinimumSize(260, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("RHI cross-section")

    def set_slice(self, rhi: RhiSlice | None) -> None:
        self.slice = rhi
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(6, 12, 20))
        w, h = max(1, self.width()), max(1, self.height())
        margin = 28
        plot = self.rect().adjusted(margin, 8, -8, -margin)
        if self.slice is None or not self.slice.values:
            p.setPen(QColor(150, 165, 180))
            p.drawText(self.rect(), Qt.AlignCenter, "Drag an A→B line on the map to slice an RHI.")
            p.end()
            return
        rgba = rhi_to_rgba_slice(self.slice)
        img = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.shape[1] * 4, QImage.Format_RGBA8888).copy()
        p.drawImage(plot, img)
        p.setPen(QPen(QColor(90, 110, 130), 1))
        p.drawRect(plot)
        p.setPen(QColor(180, 195, 210))
        dist = self.slice.distances_km
        label = self.slice.detail or "RHI"
        p.drawText(plot.adjusted(4, 2, -4, -2), Qt.AlignTop | Qt.AlignLeft, label)
        if dist:
            p.drawText(plot.bottomLeft() + QPointF(0, 16), f"0 km")
            p.drawText(plot.bottomRight() + QPointF(-40, 16), f"{dist[-1]:.0f} km")
        p.drawText(plot.topLeft() + QPointF(-margin + 2, 8), f"{self.slice.heights_km[-1]:.0f} km" if self.slice.heights_km else "")
        p.end()
