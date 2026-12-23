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
from .canvas import RadarMapView  # noqa: F401


class DbzLegend(QWidget):
    """Vertical reflectivity legend in dBZ with text labels (not colour alone)."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.product = "REF"
        self.setFixedSize(190, 190)
        self.setAccessibleName("Reflectivity legend in dBZ")
        self.setAccessibleDescription("Radar product colour scale. Missing and range-folded data are never clear air.")
        self.setToolTip("Reflectivity in dBZ — the instrument's returned power, not a rainfall rate.")
        if hasattr(state, "settingsChanged"):
            state.settingsChanged.connect(self.update)

    def set_product(self, product: str) -> None:
        text = str(product or "REF").strip().upper()
        if text != self.product:
            self.product = text
            from ...contracts import RADAR_PRODUCT_META
            from ...radar.colormap import normalize_product
            meta = RADAR_PRODUCT_META[normalize_product(text)]
            self.setAccessibleName(f"{meta.label} legend" + (f" in {meta.units}" if meta.units else ""))
            self.update()

    def entries(self) -> list[tuple[float, str]]:
        from ...radar import colormap as _cm
        if str(self.product).upper() == "REF":
            return [(float(s), c) for s, c in legend_entries(bool(getattr(self.state, "accessible_palette", False)))]
        return _cm.product_legend_entries(self.product, bool(getattr(self.state, "accessible_palette", False)))

    def value_range(self) -> tuple[float, float]:
        entries = self.entries()
        if not entries:
            return 0.0, 0.0
        return float(entries[0][0]), float(entries[-1][0])

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        entries = self.entries()
        x, top, width, height = 6.0, 6.0, 16.0, 142.0
        seg = height / len(entries)
        f = QFont("DejaVu Sans", 7)
        f.setBold(True)
        p.setFont(f)
        from ...contracts import RADAR_PRODUCT_META
        from ...radar.colormap import normalize_product, product_legend_ticks
        norm = normalize_product(self.product)
        meta = RADAR_PRODUCT_META[norm]
        ticks = product_legend_ticks(norm)
        for i, (step, color) in enumerate(entries):
            y = top + height - (i + 1) * seg
            p.fillRect(QRectF(x, y, width, seg + 0.6), QColor(color))
        for step in ticks:
            if not entries:
                break
            lo, hi = entries[0][0], entries[-1][0]
            if hi <= lo:
                continue
            frac = max(0.0, min(1.0, (float(step) - lo) / (hi - lo)))
            y = top + height - frac * height
            label = f"{step:.2f}".rstrip("0").rstrip(".") if norm.value in {"CC", "KDP", "ZDR"} else f"{step:.0f}"
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(x + width + 8, y - 7, 74, seg + 4), Qt.AlignLeft | Qt.AlignVCenter, label)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 44), 1.0))
        p.drawRect(QRectF(x, top, width, height))
        p.setPen(QColor(AMBER))
        f2 = QFont("DejaVu Sans", 8)
        f2.setBold(True)
        p.setFont(f2)
        p.drawText(QRectF(x + width + 46, top, 126, 16), Qt.AlignLeft | Qt.AlignVCenter, meta.units or "class")
        p.setPen(QColor(MUTED))
        f3 = QFont("DejaVu Sans", 7)
        p.setFont(f3)
        p.drawText(QRectF(0, top + height + 6, self.width(), 14), Qt.AlignLeft | Qt.AlignVCenter, meta.label)
        p.drawText(QRectF(0, top + height + 20, self.width(), 14), Qt.AlignLeft | Qt.AlignVCenter,
                   "Missing / RF shown separately, not clear air")
        p.end()


class DbzColorBar(QWidget):
    """Full-width 10-75 dBZ reflectivity gradient colorbar with text ticks."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.product = "REF"
        self.setFixedHeight(34)
        self.setMinimumWidth(240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("Radar product colorbar")
        self.setToolTip("Radar product colour scale — units follow the selected product.")
        if hasattr(state, "settingsChanged"):
            state.settingsChanged.connect(self.update)

    def set_product(self, product: str) -> None:
        self.product = str(product or "REF").strip().upper()
        self.update()

    def value_range(self) -> tuple[float, float]:
        from ...radar.colormap import product_colorbar_stops
        stops = product_colorbar_stops(self.product)
        if not stops:
            return (0.0, 0.0)
        return (float(stops[0][0]), float(stops[-1][0]))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        left, right, top = 8.0, w - 8.0, 3.0
        bar_h = 10.0
        width = max(10.0, right - left)
        accessible = bool(getattr(self.state, "accessible_palette", False))
        from ...radar import colormap as _cm
        from ...contracts import RADAR_PRODUCT_META
        prod = _cm.normalize_product(self.product)
        meta = RADAR_PRODUCT_META[prod]
        stops = _cm.product_colorbar_stops(prod)
        vmin = float(stops[0][0]) if stops else 0.0
        vmax = float(stops[-1][0]) if stops else 1.0
        p.setPen(Qt.NoPen)
        steps = 66
        for i in range(steps):
            val = vmin + (vmax - vmin) * i / (steps - 1)
            color = QColor(_cm.product_to_rgb(prod, val).tolist()) if prod != _cm.RadarProduct.REF else _dbz_qcolor(val, accessible)
            x0 = left + width * i / steps
            x1 = left + width * (i + 1) / steps + 0.5
            p.fillRect(QRectF(x0, top, max(1.0, x1 - x0), bar_h), color)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(BORDER_HAIRLINE), 1.0))
        p.drawRoundedRect(QRectF(left, top, width, bar_h), 3, 3)
        f = QFont("DejaVu Sans Mono", 7)
        p.setFont(f)
        fm = p.fontMetrics()
        ticks = (10, 20, 30, 40, 50, 60, 75) if prod == _cm.RadarProduct.REF else _cm.product_legend_ticks(prod)
        for tick in ticks:
            if vmax <= vmin:
                continue
            x = left + width * ((float(tick) - vmin) / (vmax - vmin))
            p.setPen(QPen(QColor(BORDER_HAIRLINE), 1.0))
            p.drawLine(QPointF(x, top + bar_h), QPointF(x, top + bar_h + 3.0))
            label = f"{tick:.0f} {meta.units}".strip() if abs(float(tick) - round(float(tick))) < 1e-6 else f"{tick:.2f}".rstrip("0").rstrip(".") + (f" {meta.units}" if meta.units else "")
            tw = fm.horizontalAdvance(label)
            tx = min(max(left, x - tw / 2.0), right - tw)
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(QRectF(tx, top + bar_h + 4.0, tw + 2.0, 11.0), Qt.AlignLeft | Qt.AlignVCenter, label)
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
                geom = "polygon on map" if has_polygon_geometry(a.geometry) else "no geometry — see text alert"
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


    def set_storm_cell(self, cell: StormCellTrack, place_label: str = "") -> None:
        """Inspector content for a selected tracked storm cell."""
        peak = float(getattr(cell, "peak_dbz", 0.0) or 0.0)
        tone_name = "red" if peak >= 55 else ("amber" if peak >= 45 else "teal")
        self.quality_pill.set_state("TRACKED CELL", tone_name)
        self.title_label.setText(f"{cell.cell_id or 'Cell'} · tracked storm cell")
        self.value_label.setText(f"{peak:.0f} dBZ")
        self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #f3f7fb;")
        eta = "—" if cell.eta_minutes is None else f"{float(cell.eta_minutes):.0f} min"
        approach = "—" if cell.closest_approach_nm is None else f"{float(cell.closest_approach_nm):.1f} nm"
        where = f" relative to {place_label}" if place_label else ""
        self.meta_label.setText(
            f"{_fmt_coord(float(cell.centroid_lat), float(cell.centroid_lon))}\n"
            f"Echo top {float(cell.echo_top_km):.1f} km MSL · Motion {_compass8(cell.heading_deg)} "
            f"({float(cell.heading_deg) % 360:.0f}°) at {float(cell.speed_mph):.0f} mph\n"
            f"ETA {eta}{where} · Closest approach {approach}"
        )
        lines: list[str] = []
        for point in (cell.track_points or []):
            try:
                mins, tlat, tlon = float(point[2]), float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError):
                continue
            lines.append(f"+{mins:.0f} min · {_fmt_coord(tlat, tlon)}")
        body = "Forecast track:\n" + ("\n".join(lines) if lines else "No forecast track points available.")
        self.body_label.setText(body)
        self.source_label.setText(
            "Source: MIST automated storm-cell tracker (reflectivity cores ≥ 45 dBZ). "
            "Track cones are guidance, not official warnings."
        )

    def set_live_pick(self, place_label: str, lat: float, lon: float, dist_km: float, bearing_deg: float,
                      alert: OfficialAlert | None, feed: AlertFeed | None) -> None:
        """Inspector content for a live radar map click or alert-popup selection."""
        if alert is not None:
            from ...radar.live_tiles import alert_category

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
        elif feed.state in {"sample", "replay", "loading"}:
            msg = ("Alerts are not current in this mode. Archived or sample alerts are "
                   "never shown as current warnings.")
        else:
            with_geom = sum(1 for a in feed.current_alerts() if has_polygon_geometry(a.geometry))
            no_geom = len(feed.current_alerts()) - with_geom
            msg = "No active alert polygon covers this point."
            if no_geom:
                msg += f" {no_geom} active alert(s) have no geometry; read them in the alert panel."
        self.body_label.setText(msg)
        self.source_label.setText("Source: NWS official alerts feed; live reflectivity from IEM NEXRAD / NOAA MRMS. Units dBZ, not rainfall rate.")

