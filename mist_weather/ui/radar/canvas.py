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

from .layers import (
    STORM_CENTER,
    TOWNS,
    ROADS,
    LOCAL_ROADS,
    WATER_BLOBS,
    TERRAIN_BLOBS,
    _repolish,
    _set_active,
    _fmt_coord,
    _env_truthy,
    _compass8,
    _strike_age_seconds,
    _cell_stroke_hex,
    _rings_to_path,
    _spc_risk_tone,
    _dbz_qcolor,
    _ring_latlon,
    _geometry_rings,
    has_polygon_geometry,
    _geometry_points,
    geometry_to_path,
    composite_rgba,
    rgba_to_qimage,
    _TileSignals,
    _TileFetchWorker,
    _LiveFrameSignals,
    _LiveFramesRunnable,
    _SpcSignals,
    _SpcRunnable,
)


class RadarMapView(QWidget):
    """Pan/zoom 2D map with live tiles, replay reflectivity, comparison and picking."""

    sampleChanged = Signal(object)   # VolumeSample | None
    liveLocationPicked = Signal(float, float, object)   # lat, lon, alert | None
    cellSelected = Signal(object)   # StormCellTrack | None
    rhiTransectChanged = Signal(object)   # RhiTransect | None
    productChanged = Signal(str)
    liveTilesUpdated = Signal()

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.setMinimumSize(260, 220)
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
        self.product = "REF"
        self.split_products: tuple[str, str] | None = None
        self.rhi_mode = False
        self.rhi_transect = None
        self._rhi_start: tuple[float, float] | None = None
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
        # Tactical overlays: SPC outlook polygons, tracked storm cells, lightning.
        self.show_spc = False
        self.show_cells = True
        self.show_lightning = True
        self.spc_day = 1
        self.spc_product = "cat"
        self.spc_polygons: list[SpcOutlookPolygon] = []
        self.spc_risk: SpcLocationRisk | None = None
        self.storm_cells: list[StormCellTrack] = []
        self.lightning_strikes: list[LightningStrike] = []
        self.selected_cell: StormCellTrack | None = None
        self._cell_hit_rects: list[tuple[QRectF, StormCellTrack]] = []
        self._cell_anchors: list[tuple[QPointF, StormCellTrack]] = []
        self._alert_card_rect: QRectF | None = None
        self._cursor_latlon: tuple[float, float] | None = None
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

    def set_product(self, product: str) -> None:
        text = str(product or "REF").strip().upper()
        if text != self.product:
            self.product = text
            self.update()
            self.productChanged.emit(text)

    def set_split_products(self, left: str | None, right: str | None) -> None:
        """Enable synchronized dual-pane rendering on one shared canvas."""
        if not left or not right:
            self.split_products = None
        else:
            self.split_products = (str(left).upper(), str(right).upper())
        self.update()

    def set_rhi_mode(self, enabled: bool) -> None:
        self.rhi_mode = bool(enabled)
        self.setCursor(Qt.CrossCursor if self.rhi_mode else Qt.OpenHandCursor)
        self.update()

    def set_rhi_transect(self, transect) -> None:
        self.rhi_transect = transect
        self.update()

    def clear_rhi_transect(self) -> None:
        self.rhi_transect = None
        self._rhi_start = None
        self.update()
        self.rhiTransectChanged.emit(None)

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

    # ---- tactical overlay data ---------------------------------------
    def set_spc_polygons(self, polygons: list[SpcOutlookPolygon] | None) -> None:
        self.spc_polygons = list(polygons or [])
        self.update()

    def set_spc_risk(self, risk: SpcLocationRisk | None) -> None:
        self.spc_risk = risk
        self.update()

    def set_spc_selection(self, day: int, product: str) -> None:
        self.spc_day = int(day)
        self.spc_product = str(product or "cat")
        self.update()

    def set_storm_cells(self, cells: list[StormCellTrack] | None) -> None:
        self.storm_cells = list(cells or [])
        if self.selected_cell is not None and self.selected_cell not in self.storm_cells:
            self.selected_cell = None
        self.update()

    def set_lightning_strikes(self, strikes: list[LightningStrike] | None) -> None:
        self.lightning_strikes = list(strikes or [])
        self.update()

    def select_cell(self, cell: StormCellTrack | None) -> None:
        self.selected_cell = cell
        self.update()

    def cell_at_screen(self, x: float, y: float) -> StormCellTrack | None:
        """Return the tracked cell whose card or marker contains screen x/y."""
        pt = QPointF(float(x), float(y))
        for rect, cell in reversed(self._cell_hit_rects):
            if rect.adjusted(-5, -5, 5, 5).contains(pt):
                return cell
        for anchor, cell in self._cell_anchors:
            if (anchor.x() - pt.x()) ** 2 + (anchor.y() - pt.y()) ** 2 <= 20.0 ** 2:
                return cell
        return None

    def alert_card_at_screen(self, x: float, y: float) -> bool:
        """True when the floating alert inspection card covers screen x/y."""
        rect = self._alert_card_rect
        return bool(rect is not None and rect.contains(QPointF(float(x), float(y))))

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
        from ...radar.live_tiles import latlon_to_world_px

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

    def _image_for(self, vol: DerivedVolume, accessible: bool, product: str | None = None) -> QImage:
        prod = str(product or self.product or "REF").upper()
        key = (vol.frame_id, int(round(self.opacity * 100)), bool(accessible),
               getattr(vol, "dbz", None) is not None, prod)
        img = self._image_cache.get(key)
        if img is None:
            if prod == "REF":
                img = rgba_to_qimage(composite_rgba(vol, self.opacity, accessible))
            else:
                from ...radar.colormap import (
                    derived_product_volume, product_to_rgba_image, normalize_product, dealias_velocity,
                )
                norm = normalize_product(prod)
                grid = derived_product_volume(vol, norm)
                comp = getattr(vol, "composite_dbz", None)
                quality = getattr(vol, "composite_quality", None)
                if grid is None or quality is None or comp is None or np.shape(grid) != np.shape(comp):
                    img = QImage()
                else:
                    if norm.value in {"VEL", "SRV"}:
                        grid = dealias_velocity(grid)
                    rgba = product_to_rgba_image(
                        norm, grid, quality, self.opacity,
                        dbz=np.asarray(comp, dtype=np.float32) if norm.value == "CC" else None,
                    )
                    img = rgba_to_qimage(np.ascontiguousarray(np.flipud(rgba)))
            if len(self._image_cache) > 24:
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

    def _draw_split_products_chrome(self, p: QPainter, left_p: str, right_p: str) -> None:
        from ...radar.colormap import normalize_product, RADAR_PRODUCT_META
        w, h = self.width(), self.height()
        x = self.split_fraction * w
        p.save()
        p.setPen(QPen(QColor(4, 10, 18, 230), 2.0))
        p.drawLine(QPointF(x, 0), QPointF(x, h))
        f = QFont("DejaVu Sans", 8)
        f.setBold(True)
        p.setFont(f)
        for prod_name, ox, align in ((left_p, 12, Qt.AlignLeft), (right_p, w - 12, Qt.AlignRight)):
            meta = RADAR_PRODUCT_META[normalize_product(prod_name)]
            txt = f"{meta.label} ({meta.units})" if meta.units else meta.label
            box = QRectF(ox - 4 if align == Qt.AlignLeft else ox - 220, 10, 224, 22)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(6, 14, 24, 200))
            p.drawRoundedRect(box, 5, 5)
            p.setPen(QColor("#d6e3ef"))
            p.drawText(box, align | Qt.AlignVCenter, txt)
        p.restore()

    def _draw_rhi_overlay(self, p: QPainter) -> None:
        tr = self.rhi_transect
        if tr is None or not getattr(tr, "active", True):
            return
        a = self.latlon_to_screen(tr.start_lat, tr.start_lon)
        b = self.latlon_to_screen(tr.end_lat, tr.end_lon)
        p.save()
        p.setPen(QPen(QColor("#ffd54a"), 2.0, Qt.DashLine))
        p.drawLine(a, b)
        p.setBrush(QColor("#ffd54a"))
        for pt, label in ((a, "A"), (b, "B")):
            p.drawEllipse(pt, 4.0, 4.0)
            p.setPen(QColor("#0a1420"))
            p.drawText(QRectF(pt.x() - 8, pt.y() - 18, 16, 14), Qt.AlignCenter, label)
            p.setPen(QPen(QColor("#ffd54a"), 2.0, Qt.DashLine))
        p.restore()

    # ---- mouse / keyboard --------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            pos = event.position()
            if self.rhi_mode and self.layer_mode == "replay":
                lat, lon = self.screen_to_latlon(pos.x(), pos.y())
                self._rhi_start = (lat, lon)
                from ...contracts import RhiTransect
                self.rhi_transect = RhiTransect(
                    start_lat=lat, start_lon=lon, end_lat=lat, end_lon=lon,
                    product=self.product, active=False,
                )
                self._press_pos = pos
                self._last_pos = pos
                self._dragged = True
                event.accept()
                return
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
        if self.rhi_mode and self._rhi_start is not None and self._press_pos is not None and self.layer_mode == "replay":
            lat, lon = self.screen_to_latlon(pos.x(), pos.y())
            from ...contracts import RhiTransect
            self.rhi_transect = RhiTransect(
                start_lat=self._rhi_start[0], start_lon=self._rhi_start[1],
                end_lat=lat, end_lon=lon, product=self.product, active=False,
            )
            self.update()
            return
        if self.layer_mode in {"live", "live_radar"} and self._press_pos is None:
            self._cursor_latlon = self.screen_to_latlon(pos.x(), pos.y())
            hover_cell = self.cell_at_screen(pos.x(), pos.y()) if self.layer_mode == "live_radar" else None
            if self.layer_mode == "live_radar":
                if hover_cell is not None:
                    self.setCursor(Qt.PointingHandCursor)
                elif not self._split_drag:
                    self.setCursor(Qt.OpenHandCursor)
                self.update()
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
        if self.rhi_mode and self._rhi_start is not None and self.layer_mode == "replay":
            pos = event.position()
            lat, lon = self.screen_to_latlon(pos.x(), pos.y())
            from ...contracts import RhiTransect
            tr = RhiTransect(
                start_lat=self._rhi_start[0], start_lon=self._rhi_start[1],
                end_lat=lat, end_lon=lon, product=self.product, active=True,
            )
            self.rhi_transect = tr
            self._rhi_start = None
            self._press_pos = None
            self._last_pos = None
            self._dragged = False
            self.update()
            self.rhiTransectChanged.emit(tr)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._press_pos is not None:
            pos = event.position()
            if self._split_drag:
                self._dragged = True
            if not self._dragged:
                if self.layer_mode in {"live_radar", "live"}:
                    lat, lon = self.screen_to_latlon(pos.x(), pos.y())
                    cell = self.cell_at_screen(pos.x(), pos.y()) if self.layer_mode == "live_radar" else None
                    if cell is not None:
                        self.selected_cell = cell
                        self.cellSelected.emit(cell)
                        self.update()
                    elif self.alert_card_at_screen(pos.x(), pos.y()):
                        pass
                    else:
                        if self.selected_cell is not None:
                            self.selected_cell = None
                            self.cellSelected.emit(None)
                            self.update()
                        alert = None
                        feed = self.state.alerts
                        if (self.show_alerts or self.layer_mode == "live") and feed is not None:
                            try:
                                from ...radar.live_tiles import find_alert_at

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
    def _draw_radar(self, p: QPainter, vol: DerivedVolume, clip: QRectF | None,
                    product: str | None = None) -> None:
        g = self._grid()
        top_left = self.latlon_to_screen(g["lat_max"], g["lon_min"])
        bottom_right = self.latlon_to_screen(g["lat_min"], g["lon_max"])
        target = QRectF(top_left, bottom_right).normalized()
        img = self._image_for(vol, bool(getattr(self.state, "accessible_palette", False)), product)
        if img.isNull():
            return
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

        # NOAA SPC convective outlook polygons sit below official alerts.
        self._draw_spc_polygons(p)

        # Official NWS alert polygons, colour-coded by severity. In the live
        # location (alerts-only) layer, alerts are always drawn.
        feed = self.state.alerts
        if (self.show_alerts or self.layer_mode == "live") and feed is not None:
            from ...radar.live_tiles import alert_severity_color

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

        # Tracked storm cell cones/vectors and live lightning strikes.
        self._draw_storm_cells(p)
        self._draw_lightning(p)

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

        # Floating glass HUD: SPC legend, cell/alert inspection, crosshair readout.
        self._draw_spc_legend(p)
        self._draw_cell_inspection(p)
        self._draw_alert_inspection(p)
        self._draw_crosshair_readout(p)

        # Explicit status when no frames or the feed is unavailable.
        if self.show_reflectivity and not self.live_frames:
            msg = self.live_error or self.live_status or "Live radar frames are not loaded."
            self._draw_live_warning(p, f"LIVE RADAR UNAVAILABLE — {msg}")

    # ---- painting: tactical overlays ---------------------------------
    def _draw_arrow_head(self, p: QPainter, start: QPointF, end: QPointF, color: QColor, size: float = 7.0) -> None:
        dx, dy = end.x() - start.x(), end.y() - start.y()
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        tip = end
        left = QPointF(end.x() - ux * size + px * size * 0.45, end.y() - uy * size + py * size * 0.45)
        right = QPointF(end.x() - ux * size - px * size * 0.45, end.y() - uy * size - py * size * 0.45)
        p.save()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color.red(), color.green(), color.blue(), 235))
        p.drawPolygon(QPolygonF([tip, left, right]))
        p.restore()

    def _draw_spc_polygons(self, p: QPainter) -> None:
        if not self.show_spc or not self.spc_polygons:
            return
        op = max(0.0, min(1.0, self.opacity))
        p.save()
        for poly in self.spc_polygons:
            path = _rings_to_path(poly.rings, self.latlon_to_screen)
            if path.isEmpty():
                continue
            stroke = QColor(poly.stroke_hex or poly.fill_hex or ACCENT)
            fill = QColor(poly.fill_hex or poly.stroke_hex or ACCENT)
            fill.setAlpha(int(30 + 32 * op))
            stroke.setAlpha(int(170 + 70 * op))
            p.setBrush(fill)
            p.setPen(QPen(stroke, 1.9))
            p.drawPath(path)
        p.restore()

    def _draw_spc_legend(self, p: QPainter) -> None:
        if not self.show_spc or not self.spc_polygons:
            return
        seen: dict[str, str] = {}
        for poly in self.spc_polygons:
            if poly.label and poly.label not in seen:
                seen[poly.label] = SPC_COLORS.get(poly.label, poly.stroke_hex or ACCENT)
        if not seen:
            return
        ordered = sorted(seen.items(), key=lambda kv: SPC_RISK_RANK.get(kv[0], 0), reverse=True)
        title = f"SPC DAY {int(self.spc_day)} · {str(self.spc_product).upper()}"
        f_title = QFont("DejaVu Sans", 7)
        f_title.setBold(True)
        f_title.setLetterSpacing(QFont.AbsoluteSpacing, 0.6)
        f_item = QFont("DejaVu Sans Mono", 7)
        item_w = 0.0
        p.setFont(f_item)
        fm = p.fontMetrics()
        for label, _col in ordered:
            item_w = max(item_w, fm.horizontalAdvance(label) + 18.0)
        p.setFont(f_title)
        title_w = p.fontMetrics().horizontalAdvance(title) + 8.0
        box_w = max(118.0, title_w, item_w + 18.0)
        box_h = 24.0 + len(ordered) * 15.0
        x, y = 15.0, 52.0
        rect = QRectF(x, y, box_w, box_h)
        p.setPen(QPen(QColor(ACTIVE_BORDER), 1.0))
        p.setBrush(QColor(9, 17, 28, 212))
        p.drawRoundedRect(rect, 8, 8)
        p.setFont(f_title)
        p.setPen(QColor(TEXT_SECONDARY))
        p.drawText(QRectF(x + 9, y + 4, box_w - 18, 14), Qt.AlignLeft | Qt.AlignVCenter, title)
        row_y = y + 21.0
        for label, color in ordered:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(x + 14, row_y + 7), 3.6, 3.6)
            p.setFont(f_item)
            p.setPen(QColor(TEXT_PRIMARY))
            p.drawText(QRectF(x + 23, row_y, box_w - 28, 14), Qt.AlignLeft | Qt.AlignVCenter, label)
            row_y += 15.0

    def _draw_storm_cells(self, p: QPainter) -> None:
        self._cell_hit_rects = []
        self._cell_anchors = []
        if not self.show_cells or not self.storm_cells:
            return
        w, h = self.width(), self.height()
        op = max(0.15, min(1.0, self.opacity))
        p.save()
        for cell in self.storm_cells:
            try:
                lat = float(cell.centroid_lat)
                lon = float(cell.centroid_lon)
            except (TypeError, ValueError, AttributeError):
                continue
            q = self.latlon_to_screen(lat, lon)
            if q.x() < -280 or q.x() > w + 280 or q.y() < -170 or q.y() > h + 170:
                continue
            stroke = QColor(_cell_stroke_hex(cell.peak_dbz))
            # Translucent swept forecast cone.
            cone_path = _rings_to_path([cell.cone_polygon] if cell.cone_polygon else [], self.latlon_to_screen)
            if not cone_path.isEmpty():
                fill = QColor(stroke)
                fill.setAlpha(int(24 + 20 * op))
                pen = QPen(QColor(45, 212, 191, 150), 1.3, Qt.DashLine)
                p.setBrush(fill)
                p.setPen(pen)
                p.drawPath(cone_path)
            # Track line and 15/30/45/60-minute markers.
            pts: list[tuple[float, float, float]] = []
            for point in (cell.track_points or []):
                try:
                    pts.append((float(point[2]), float(point[0]), float(point[1])))
                except (TypeError, ValueError, IndexError):
                    continue
            pts.sort(key=lambda item: item[0])
            track = QPainterPath()
            track.moveTo(q)
            screen_pts: list[tuple[float, QPointF]] = []
            for mins, tlat, tlon in pts:
                tp = self.latlon_to_screen(tlat, tlon)
                track.lineTo(tp)
                screen_pts.append((mins, tp))
            if screen_pts:
                track_pen = QPen(QColor(stroke.red(), stroke.green(), stroke.blue(), 225), 1.8)
                p.setBrush(Qt.NoBrush)
                p.setPen(track_pen)
                p.drawPath(track)
                last = screen_pts[-1][1]
                prev = screen_pts[-2][1] if len(screen_pts) > 1 else q
                self._draw_arrow_head(p, prev, last, stroke, 8.0)
                for mins, tp in screen_pts:
                    p.setPen(QPen(QColor(6, 13, 22, 230), 2.0))
                    p.setBrush(QColor(stroke))
                    p.drawEllipse(tp, 2.8, 2.8)
                    if self.show_labels:
                        p.setFont(QFont("DejaVu Sans", 6))
                        p.setPen(QColor(TEXT_MUTED))
                        p.drawText(QRectF(tp.x() - 15, tp.y() + 4, 30, 11), Qt.AlignHCenter, f"{int(round(mins))}m")
            # Glow + centroid marker.
            glow = QRadialGradient(q, 16.0)
            inner = QColor(stroke)
            inner.setAlpha(125)
            outer = QColor(stroke)
            outer.setAlpha(0)
            glow.setColorAt(0.0, inner)
            glow.setColorAt(1.0, outer)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(glow))
            p.drawEllipse(q, 16.0, 16.0)
            p.setBrush(QColor(stroke))
            p.setPen(QPen(QColor("#07101a"), 2.0))
            p.drawEllipse(q, 5.2, 5.2)
            self._cell_anchors.append((q, cell))
            # Clickable floating cell card.
            line1 = (f"{cell.cell_id or 'CELL'} · {float(cell.peak_dbz):.0f} dBZ · "
                     f"{_compass8(cell.heading_deg)} {float(cell.speed_mph):.0f} mph")
            line2 = f"ET {float(cell.echo_top_km):.1f} km"
            if cell.eta_minutes is not None:
                line2 += f" · ETA {float(cell.eta_minutes):.0f}m"
            if cell.closest_approach_nm is not None:
                line2 += f" · {float(cell.closest_approach_nm):.0f} nm"
            f1 = QFont("DejaVu Sans Mono", 7)
            f1.setBold(True)
            p.setFont(f1)
            w1 = p.fontMetrics().horizontalAdvance(line1)
            f2 = QFont("DejaVu Sans Mono", 6)
            p.setFont(f2)
            w2 = p.fontMetrics().horizontalAdvance(line2)
            bw = max(w1, w2) + 18.0
            bh = 32.0
            bx = min(max(8.0, q.x() + 14.0), max(8.0, w - bw - 8.0))
            by = min(max(8.0, q.y() - bh - 10.0), max(8.0, h - bh - 8.0))
            rect = QRectF(bx, by, bw, bh)
            selected = self.selected_cell is cell
            border = QColor(ACCENT) if selected else QColor(stroke.red(), stroke.green(), stroke.blue(), 170)
            p.setPen(QPen(border, 2.0 if selected else 1.0))
            p.setBrush(QColor(9, 17, 28, 228))
            p.drawRoundedRect(rect, 7, 7)
            p.setFont(f1)
            p.setPen(QColor(TEXT_PRIMARY))
            p.drawText(rect.adjusted(9, 3, -8, -16), Qt.AlignLeft | Qt.AlignVCenter, line1)
            p.setFont(f2)
            p.setPen(QColor(TEXT_SECONDARY))
            p.drawText(rect.adjusted(9, 16, -8, -3), Qt.AlignLeft | Qt.AlignVCenter, line2)
            self._cell_hit_rects.append((rect, cell))
        p.restore()

    def _draw_cell_inspection(self, p: QPainter) -> None:
        cell = self.selected_cell
        if cell is None:
            return
        w, h = self.width(), self.height()
        box_w = min(262.0, max(210.0, w - 36.0))
        box_h = 136.0
        x = max(10.0, w - box_w - 14.0)
        y = 54.0 if (self.current_alert is None or not self.show_alerts) else min(h - box_h - 10.0, 202.0)
        rect = QRectF(x, y, box_w, box_h)
        stroke = QColor(_cell_stroke_hex(cell.peak_dbz))
        p.setPen(QPen(stroke, 1.2))
        p.setBrush(QColor(9, 17, 28, 232))
        p.drawRoundedRect(rect, 9, 9)
        f_cap = QFont("DejaVu Sans", 7)
        f_cap.setBold(True)
        f_cap.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
        p.setFont(f_cap)
        p.setPen(QColor(ACCENT))
        p.drawText(QRectF(x + 11, y + 7, box_w - 22, 13), Qt.AlignLeft | Qt.AlignVCenter, "TRACKED STORM CELL")
        f_title = QFont("DejaVu Sans", 11)
        f_title.setBold(True)
        p.setFont(f_title)
        p.setPen(QColor(TEXT_PRIMARY))
        p.drawText(QRectF(x + 11, y + 22, box_w - 22, 20), Qt.AlignLeft | Qt.AlignVCenter,
                   f"{cell.cell_id or 'CELL'} · {float(cell.peak_dbz):.0f} dBZ")
        eta = "—" if cell.eta_minutes is None else f"{float(cell.eta_minutes):.0f} min"
        approach = "—" if cell.closest_approach_nm is None else f"{float(cell.closest_approach_nm):.1f} nm"
        lines = [
            f"Echo top: {float(cell.echo_top_km):.1f} km MSL",
            f"Motion: {_compass8(cell.heading_deg)} ({float(cell.heading_deg) % 360:.0f}°) at {float(cell.speed_mph):.0f} mph",
            f"ETA to location: {eta} · Closest approach: {approach}",
            f"Centroid: {_fmt_coord(float(cell.centroid_lat), float(cell.centroid_lon))}",
            "Cone is automated guidance, not an official warning.",
        ]
        f_body = QFont("DejaVu Sans", 8)
        p.setFont(f_body)
        p.setPen(QColor(TEXT_SECONDARY))
        p.drawText(QRectF(x + 11, y + 45, box_w - 22, box_h - 52), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
                   "\n".join(lines))

    def _draw_lightning(self, p: QPainter) -> None:
        if not self.show_lightning or not self.lightning_strikes:
            return
        w, h = self.width(), self.height()
        p.save()
        for strike in self.lightning_strikes[:500]:
            try:
                lat = float(strike.lat)
                lon = float(strike.lon)
            except (TypeError, ValueError, AttributeError):
                continue
            age = _strike_age_seconds(strike)
            if age > 900.0:
                continue
            q = self.latlon_to_screen(lat, lon)
            if q.x() < -20 or q.x() > w + 20 or q.y() < -20 or q.y() > h + 20:
                continue
            if age < 120.0:
                color = QColor("#e0f2fe")
                glow_color = QColor("#38bdf8")
            elif age < 300.0:
                color = QColor(SEVERE_AMBER)
                glow_color = QColor(SEVERE_AMBER)
            else:
                color = QColor(TEXT_MUTED)
                glow_color = QColor("#647992")
            glow = QRadialGradient(q, 12.0)
            c0 = QColor(glow_color)
            c0.setAlpha(140 if age < 120.0 else (90 if age < 300.0 else 45))
            c1 = QColor(glow_color)
            c1.setAlpha(0)
            glow.setColorAt(0.0, c0)
            glow.setColorAt(1.0, c1)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(glow))
            p.drawEllipse(q, 12.0, 12.0)
            if age < 120.0:
                frac = max(0.0, min(1.0, age / 120.0))
                if frac < 0.75:
                    ring = QColor("#38bdf8")
                    ring.setAlpha(int(190 * (1.0 - frac / 0.75)))
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(ring, 1.4))
                    p.drawEllipse(q, 5.0 + 15.0 * frac, 5.0 + 15.0 * frac)
            bolt = QPainterPath()
            bolt.moveTo(q.x() + 0.5, q.y() - 9.0)
            bolt.lineTo(q.x() - 3.0, q.y() - 2.0)
            bolt.lineTo(q.x() + 1.0, q.y() - 1.0)
            bolt.lineTo(q.x() - 2.5, q.y() + 5.0)
            bolt.lineTo(q.x() + 3.0, q.y() + 5.0)
            bolt.lineTo(q.x() - 0.5, q.y() + 11.0)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(color, 2.2 if age < 120.0 else 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(bolt)
        p.restore()

    def _draw_alert_inspection(self, p: QPainter) -> None:
        alert = self.current_alert
        alerts_on = self.show_alerts or self.layer_mode == "live"
        if alert is None or not alerts_on or self.layer_mode not in {"live", "live_radar"}:
            self._alert_card_rect = None
            return
        w, h = self.width(), self.height()
        box_w = min(274.0, max(210.0, w - 36.0))
        box_h = 142.0
        x = max(10.0, w - box_w - 14.0)
        y = 54.0
        rect = QRectF(x, y, box_w, box_h)
        self._alert_card_rect = rect
        p.setPen(QPen(QColor(SEVERE_AMBER), 1.2))
        p.setBrush(QColor(9, 17, 28, 236))
        p.drawRoundedRect(rect, 9, 9)
        cap = QFont("DejaVu Sans", 7)
        cap.setBold(True)
        cap.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
        p.setFont(cap)
        p.setPen(QColor(SEVERE_AMBER))
        p.drawText(QRectF(x + 11, y + 7, box_w - 22, 13), Qt.AlignLeft | Qt.AlignVCenter, "OFFICIAL NWS ALERT")
        title_f = QFont("DejaVu Sans", 11)
        title_f.setBold(True)
        p.setFont(title_f)
        p.setPen(QColor(TEXT_PRIMARY))
        p.drawText(QRectF(x + 11, y + 22, box_w - 22, 20), Qt.AlignLeft | Qt.AlignVCenter, alert.event or "Alert")
        meta_f = QFont("DejaVu Sans", 8)
        p.setFont(meta_f)
        p.setPen(QColor(TEXT_SECONDARY))
        expiry = format_utc(alert.expires or alert.ends, "%a %b %d, %H:%M UTC")
        meta = f"{alert.sender_name or 'issuing authority'} · Expires {expiry}"
        p.drawText(QRectF(x + 11, y + 43, box_w - 22, 14), Qt.AlignLeft | Qt.AlignVCenter, meta)
        detail = (alert.headline or alert.instruction or alert.description or "Follow official guidance.").strip()
        if len(detail) > 210:
            detail = detail[:207].rstrip() + "…"
        p.setPen(QColor("#d5e1ef"))
        p.drawText(QRectF(x + 11, y + 60, box_w - 22, box_h - 82), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, detail)
        p.setFont(QFont("DejaVu Sans", 7))
        p.setPen(QColor(TEXT_MUTED))
        p.drawText(QRectF(x + 11, y + box_h - 19, box_w - 22, 12), Qt.AlignLeft | Qt.AlignVCenter,
                   "Click the map elsewhere to dismiss")

    def _draw_crosshair_readout(self, p: QPainter) -> None:
        if self.layer_mode not in {"live", "live_radar"}:
            return
        if self._cursor_latlon is not None:
            lat, lon = self._cursor_latlon
        else:
            lat, lon = self._center_lat_lon()
        place = getattr(self.state, "place", None)
        where = ""
        if place is not None:
            try:
                plabel = getattr(place, "label", "location")
                try:
                    from ...radar.live_tiles import bearing_deg, haversine_km

                    dist = haversine_km(float(place.lat), float(place.lon), lat, lon)
                    bearing = bearing_deg(float(place.lat), float(place.lon), lat, lon)
                except Exception:
                    dist, bearing = 0.0, 0.0
                where = f" · {dist:.1f} km @ {bearing:03.0f}° from {plabel}"
            except Exception:
                where = ""
        text = f"{_fmt_coord(lat, lon)}{where}"
        w, h = self.width(), self.height()
        f = QFont("DejaVu Sans Mono", 7)
        p.setFont(f)
        tw = min(w - 28.0, p.fontMetrics().horizontalAdvance(text) + 18.0)
        rect = QRectF(14.0, h - 54.0, max(120.0, tw), 20.0)
        p.setPen(QPen(QColor(BORDER_HAIRLINE), 1.0))
        p.setBrush(QColor(9, 17, 28, 212))
        p.drawRoundedRect(rect, 6, 6)
        p.setPen(QColor(TEXT_SECONDARY))
        p.drawText(rect.adjusted(8, 0, -8, 0), Qt.AlignLeft | Qt.AlignVCenter, text)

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
            from ...radar.colormap import normalize_product, RADAR_PRODUCT_META
            meta = RADAR_PRODUCT_META[normalize_product(self.product)]
            title = f"OBSERVED  ·  HISTORICAL REPLAY  ·  {meta.label.upper()}" + (f" ({meta.units})" if meta.units else "")
            title_col = AMBER
            sub = f"KTLX · 20 May 2013 · {meta.label.lower()} · units {meta.units or 'class'}"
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
                elif self.split_products is not None:
                    left_p, right_p = self.split_products
                    split_x = self.split_fraction * w
                    self._draw_radar(p, vol_a, QRectF(0, 0, split_x, self.height()), left_p)
                    self._draw_radar(p, vol_a, QRectF(split_x, 0, w - split_x, self.height()), right_p)
                    self._draw_towns(p)
                    self._draw_split_products_chrome(p, left_p, right_p)
                else:
                    self._draw_radar(p, vol_a, None)
                    self._draw_towns(p)
                self._draw_pin(p, *STORM_CENTER, "Moore, OK")
                self._draw_selected(p)
                self._draw_rhi_overlay(p)
            else:
                # Missing or unavailable slot: blank out every radar pixel, marker and split.
                self._draw_missing(p, ref)
        else:
            self._draw_spc_polygons(p)
            self._draw_alerts(p)
            self._draw_storm_cells(p)
            self._draw_lightning(p)
            lat, lon, label = self._place()
            self._draw_pin(p, lat, lon, label)
            self._draw_spc_legend(p)
            self._draw_cell_inspection(p)
            self._draw_alert_inspection(p)
            self._draw_crosshair_readout(p)
            feed = self.state.alerts
            msg = ""
            if feed is None:
                msg = "Alert feed not loaded. This is not an all-clear."
            elif not feed.current_alerts():
                msg = feed.detail or ("No active alerts returned for this location."
                                      if feed.state == "none" else "Alert feed unavailable. This is not an all-clear.")
            else:
                with_geom = sum(1 for a in feed.current_alerts() if has_polygon_geometry(a.geometry))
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



# ---------------------------------------------------------------------------
# Optional GPU texture path for 2D sweeps (LUT shader), with CPU fallback.
# ---------------------------------------------------------------------------
GL_SWEEP_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec2 a_pos;
out vec2 v_uv;
void main() {
    v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

GL_SWEEP_FRAGMENT_SHADER = """
#version 330 core
uniform sampler2D u_values;   // R32F scalar field
uniform sampler2D u_lut;      // RGBA lookup table (256 x 1)
uniform vec2 u_range;
uniform float u_opacity;
uniform float u_blend;
in vec2 v_uv;
out vec4 fragColor;
void main() {
    float v = texture(u_values, v_uv).r;
    if (v != v || v < u_range.x) { discard; }
    float t = clamp((v - u_range.x) / max(1e-5, u_range.y - u_range.x), 0.0, 1.0);
    vec4 c = texture(u_lut, vec2(t, 0.5));
    fragColor = vec4(c.rgb, c.a * u_opacity * u_blend);
}
"""


def gl_sweep_available() -> bool:
    """True when a QOpenGLWidget path can be constructed in this Qt build."""
    try:
        from PySide6.QtOpenGLWidgets import QOpenGLWidget  # noqa: F401
        return True
    except Exception:
        return False


def cpu_lut_apply(values: np.ndarray, lut_rgba: np.ndarray, vmin: float, vmax: float,
                  opacity: float = 1.0) -> np.ndarray:
    """CPU fallback that produces the same mapping as the GL sweep shader."""
    arr = np.asarray(values, dtype=np.float32)
    lut = np.asarray(lut_rgba, dtype=np.uint8)
    if lut.ndim != 2 or lut.shape[1] != 4 or lut.shape[0] < 2:
        return np.zeros(arr.shape + (4,), dtype=np.uint8)
    finite = np.isfinite(arr)
    t = np.clip((np.nan_to_num(arr, nan=float(vmin)) - float(vmin)) / max(1e-5, float(vmax) - float(vmin)), 0.0, 1.0)
    idx = np.round(t * (lut.shape[0] - 1)).astype(np.int32)
    out = lut[idx].copy()
    out[~finite] = 0
    out[..., 3] = np.clip(out[..., 3].astype(np.float32) * float(opacity), 0, 255).astype(np.uint8)
    return out
