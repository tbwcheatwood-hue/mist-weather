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
from .split_view import SplitPaneController, SPLIT_PRESETS, sync_bounds
from .cross_section import RhiWidget, compute_rhi, transect_from_points
from . import timeline as radar_timeline
from ...contracts import RhiTransect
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
from .canvas import (
    RadarMapView,
)
from .controls import (
    DbzLegend,
    DbzColorBar,
    InspectorPanel,
)


class RadarRoomWorkspace(QWidget):
    """Radar Room workspace: live radar tiles, replay, shared cursor, inspector."""

    openCellInStormLab = Signal(object)        # StormCellTrack
    rhiTransectChanged = Signal(object)        # RhiTransect | None
    productChanged = Signal(str)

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
        self._speed = 1
        self._spc_request = 0
        self._spc_loading = False
        self._spc_runnable: _SpcRunnable | None = None
        self._spc_status: dict = {}
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(750)
        self._live_timer.timeout.connect(self._advance_live)
        self.setMinimumSize(500, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        # ---- header (two rows so it fits narrow center panes) ---------
        head_box = QVBoxLayout()
        head_box.setSpacing(4)
        head_top = QHBoxLayout()
        head_top.setSpacing(8)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel("Radar Room")
        title.setObjectName("pageTitle")
        subtitle = QLabel("A map that tells you what you are looking at.")
        subtitle.setObjectName("muted")
        subtitle.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._radar_subtitle = subtitle
        titles.addWidget(title)
        titles.addWidget(subtitle)
        head_top.addLayout(titles, 1)
        self.observed_pill = Pill("OBSERVED", "blue")
        self.mode_pill = Pill("HISTORICAL REPLAY", "amber")
        self.spc_risk_pill = Pill("SPC", "muted")
        self.spc_risk_pill.setVisible(False)
        self.spc_risk_pill.setToolTip("Active NOAA SPC convective outlook risk for the selected location (from parsed SPC polygons).")
        head_top.addWidget(self.observed_pill, 0, Qt.AlignVCenter)
        head_top.addWidget(self.mode_pill, 0, Qt.AlignVCenter)
        head_box.addLayout(head_top)
        head_bottom = QHBoxLayout()
        head_bottom.setSpacing(8)
        loc_label = QLabel("LOCATION")
        loc_label.setObjectName("small")
        head_bottom.addWidget(loc_label)
        self.location_combo = QComboBox()
        self.location_combo.setObjectName("radarLocationSwitcher")
        self.location_combo.setMinimumWidth(160)
        self.location_combo.setAccessibleName("Choose location for Radar Room")
        self.location_combo.setToolTip("Switch the active location. Today, Radar Room and Storm Lab stay in sync.")
        self.location_combo.currentIndexChanged.connect(self._on_location_combo_changed)
        head_bottom.addWidget(self.location_combo)
        head_bottom.addWidget(self.spc_risk_pill, 0, Qt.AlignVCenter)
        head_bottom.addStretch(1)
        head_box.addLayout(head_bottom)
        root.addLayout(head_box)

        # ---- map + side panel ----------------------------------------
        body = QHBoxLayout()
        body.setSpacing(10)
        map_card = QFrame()
        map_card.setObjectName("card")
        map_lay = QVBoxLayout(map_card)
        map_lay.setContentsMargins(0, 0, 0, 0)
        map_lay.setSpacing(0)
        self.map_view = RadarMapView(state)
        self.split_controller = SplitPaneController(self)
        self.rhi_widget = RhiWidget()
        self.product = "REF"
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
        self.btn_layer_live_radar.setToolTip("Keyless live animated NEXRAD composites from Iowa Environmental Mesonet (IEM), with MRMS composite fallback.")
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
        self.toggle_spc = QPushButton("SPC Outlook")
        self.toggle_cells = QPushButton("Storm Cells & Cones")
        self.toggle_lightning = QPushButton("Lightning")
        for btn, checked, tip in (
            (self.toggle_spc, False, "Show or hide official NOAA SPC convective outlook polygons (live radar map)."),
            (self.toggle_cells, True, "Show or hide tracked storm-cell centroids, motion vectors and forecast cones (live radar map)."),
            (self.toggle_lightning, True, "Show or hide recent lightning strikes, age-coded by recency (live radar map)."),
        ):
            btn.setCheckable(True)
            btn.setChecked(checked)
            btn.setProperty("role", "toggle")
            btn.setMinimumHeight(30)
            btn.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            btn.setToolTip(tip)
            btn.setAccessibleName(tip)
            btn.toggled.connect(self._apply_layer_toggles)
            lc.addWidget(btn)
        spc_row = QHBoxLayout()
        spc_row.setSpacing(5)
        self.spc_day_combo = QComboBox()
        for day in (1, 2, 3):
            self.spc_day_combo.addItem(f"Day {day}", day)
        self.spc_day_combo.setToolTip("SPC convective outlook day (Day 1, Day 2 or Day 3 categorical).")
        self.spc_day_combo.setAccessibleName("SPC outlook day")
        self.spc_day_combo.setMinimumHeight(26)
        self.spc_day_combo.currentIndexChanged.connect(self._on_spc_selection_changed)
        spc_row.addWidget(self.spc_day_combo, 1)
        self.spc_product_combo = QComboBox()
        for label, product in (("Cat", "cat"), ("Torn", "torn"), ("Hail", "hail"), ("Wind", "wind")):
            self.spc_product_combo.addItem(label, product)
        self.spc_product_combo.setToolTip("SPC outlook product: categorical risk, or Day 1 torn/hail/wind probabilities.")
        self.spc_product_combo.setAccessibleName("SPC outlook product")
        self.spc_product_combo.setMinimumHeight(26)
        self.spc_product_combo.currentIndexChanged.connect(self._on_spc_selection_changed)
        spc_row.addWidget(self.spc_product_combo, 1)
        lc.addLayout(spc_row)
        lc.addWidget(HLine())
        legend_title = QLabel("RADAR PRODUCT")
        legend_title.setObjectName("sectionTitle")
        lc.addWidget(legend_title)
        self.product_combo = QComboBox()
        from ...contracts import RADAR_PRODUCT_META
        for _prod, _meta in RADAR_PRODUCT_META.items():
            self.product_combo.addItem(f"{_meta.label}" + (f" ({_meta.units})" if _meta.units else ""), _prod.value)
        self.product_combo.setToolTip("Choose the radar product shown on the map and report.")
        self.product_combo.setAccessibleName("Radar product selector")
        self.product_combo.currentIndexChanged.connect(self._on_product_combo)
        lc.addWidget(self.product_combo)
        self.split_combo = QComboBox()
        self.split_combo.addItem("Single pane", "")
        for _preset in SPLIT_PRESETS:
            self.split_combo.addItem(f"Split · {_preset}", _preset)
        self.split_combo.setToolTip("Synchronized dual-pane view with locked pan, zoom, crosshair and time.")
        self.split_combo.setAccessibleName("Dual-pane split preset")
        self.split_combo.currentIndexChanged.connect(self._on_split_combo)
        lc.addWidget(self.split_combo)
        self.rhi_button = QPushButton("RHI cross-section")
        self.rhi_button.setCheckable(True)
        self.rhi_button.setToolTip("Drag an A→B line on the map to slice all elevation tilts vertically.")
        self.rhi_button.toggled.connect(self._on_rhi_toggled)
        lc.addWidget(self.rhi_button)
        self.legend = DbzLegend(state)
        lc.addWidget(self.legend)
        side.addWidget(layer_card, 0)

        # Tracked storm-cell list card (hidden until cells are available).
        self.cell_card = QFrame()
        self.cell_card.setObjectName("card")
        cell_lay = QVBoxLayout(self.cell_card)
        cell_lay.setContentsMargins(11, 10, 11, 11)
        cell_lay.setSpacing(6)
        cell_title = QLabel("TRACKED CELLS")
        cell_title.setObjectName("sectionTitle")
        cell_lay.addWidget(cell_title)
        self.cell_list_layout = QVBoxLayout()
        self.cell_list_layout.setContentsMargins(0, 0, 0, 0)
        self.cell_list_layout.setSpacing(4)
        cell_lay.addLayout(self.cell_list_layout)
        self.cell_card.setVisible(False)
        side.addWidget(self.cell_card, 0)

        self.cell_detail = CellDetailCard()
        side.addWidget(self.cell_detail, 0)

        self.inspector = InspectorPanel()
        side.addWidget(self.inspector, 0)
        self.rhi_widget.setFixedHeight(180)
        side.addWidget(self.rhi_widget, 0)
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
        self.colorbar = DbzColorBar(state)
        cl.addWidget(self.colorbar)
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
        self.speed_buttons: dict[float, QPushButton] = {}
        for label, factor in (("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0)):
            sp = QPushButton(label)
            sp.setProperty("role", "seg")
            sp.setCheckable(True)
            sp.setChecked(factor == 1.0)
            sp.setProperty("active", factor == 1.0)
            sp.setFixedHeight(24)
            sp.setToolTip("Playback speed multiplier for the radar loop")
            sp.clicked.connect(lambda _=False, f=factor: self._set_speed(f))
            row1.addWidget(sp)
            self.speed_buttons[factor] = sp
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
        self.live_retry_btn.setToolTip("Fetch the live radar frame index again (keyless IEM NEXRAD).")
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
        self.map_view.rhiTransectChanged.connect(self._on_rhi_transect)
        self.cell_detail.openInStormLab.connect(self._open_cell_in_storm_lab)
        self.split_controller.changed.connect(self._on_split_changed)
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

        self.map_view.cellSelected.connect(self._on_cell_selected)
        for sig_name in ("stormCellsChanged", "lightningChanged", "spcChanged"):
            sig = getattr(state, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(self._on_state_tactical_changed)
                except Exception:
                    pass

        populate_location_combo(self.location_combo, self.state)
        self._populate_compare_combo()
        cfg = getattr(self.state, "config", None)
        initial_product = str(getattr(cfg, "radar_product", "REF") or "REF").upper()
        self.set_product(initial_product, _from_config=True)
        if bool(getattr(cfg, "split_pane_enabled", False)):
            left = str(getattr(cfg, "split_left_product", "REF") or "REF")
            right = str(getattr(cfg, "split_right_product", "SRV") or "SRV")
            self.set_split_pane(True, left, right)
        self._on_cursor_changed()
        self._on_playing_changed(bool(getattr(state, "playing", False)))
        self._load_state_tactical()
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

    # ---- responsive layout -------------------------------------------
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_responsive_layout()

    def _apply_responsive_layout(self) -> None:
        narrow = int(self.width()) < 900
        side = getattr(self, "side_scroll", None)
        if side is not None:
            target = 230 if narrow else 234
            if side.width() != target:
                side.setFixedWidth(target)
        hint = getattr(self, "compare_hint", None)
        if hint is not None:
            hint.setVisible(not narrow)
        cursor_hint = getattr(self, "cursor_hint", None)
        if cursor_hint is not None:
            cursor_hint.setVisible(not narrow)
        slider = getattr(self, "opacity_slider", None)
        if slider is not None:
            slider.setFixedWidth(96 if narrow else 140)
        scrub = getattr(self, "live_scrubber", None)
        if scrub is not None:
            scrub.setMinimumWidth(110 if narrow else 170)
        combo = getattr(self, "compare_combo", None)
        if combo is not None:
            combo.setMinimumWidth(96 if narrow else 132)
        sub = getattr(self, "_radar_subtitle", None)
        if sub is not None:
            sub.setVisible(not narrow)

    # ---- public helpers used by the shell and tests ------------------
    def set_spc_polygons(self, polygons: list[SpcOutlookPolygon] | None) -> None:
        """Feed parsed NOAA SPC outlook polygons into the map overlay."""
        self.map_view.set_spc_polygons(polygons)
        self.map_view.update()

    def set_spc_risk(self, risk: SpcLocationRisk | None) -> None:
        """Show the active SPC outlook risk for the selected location in the header."""
        self.map_view.set_spc_risk(risk)
        if risk is None or not getattr(risk, "day1_label", None):
            self.spc_risk_pill.setVisible(False)
            return
        label = str(risk.day1_label)
        rank = int(getattr(risk, "day1_rank", 0) or SPC_RISK_RANK.get(label, 0))
        prob = " · ".join(getattr(risk, "active_prob_tags", None) or [])
        text = f"SPC DAY 1 · {label}" + (f" · {prob}" if prob else "")
        self.spc_risk_pill.set_state(text, _spc_risk_tone(rank))
        self.spc_risk_pill.setToolTip(
            f"Active NOAA SPC Day 1 risk at this location: {label}" + (f" ({prob})" if prob else "")
        )
        self.spc_risk_pill.setVisible(True)

    def set_spc_selection(self, day: int, product: str) -> None:
        """Select the SPC outlook day and product without triggering a fetch."""
        day = int(day)
        product = str(product or "cat")
        self.spc_day_combo.blockSignals(True)
        self.spc_product_combo.blockSignals(True)
        d_idx = self.spc_day_combo.findData(day)
        if d_idx >= 0:
            self.spc_day_combo.setCurrentIndex(d_idx)
        p_idx = self.spc_product_combo.findData(product)
        if p_idx >= 0:
            self.spc_product_combo.setCurrentIndex(p_idx)
        self.spc_day_combo.blockSignals(False)
        self.spc_product_combo.blockSignals(False)
        self.map_view.set_spc_selection(day, product)

    def set_storm_cells(self, cells: list[StormCellTrack] | None) -> None:
        """Feed tracked storm cells (cones, motion vectors, cards) into the map."""
        cells = list(cells or [])
        self.map_view.set_storm_cells(cells)
        self._rebuild_cell_list(cells)

    def set_lightning_strikes(self, strikes: list[LightningStrike] | None, *, replay: bool = False) -> None:
        """Feed recent lightning strikes into the map overlay."""
        self.map_view.set_lightning_strikes(strikes)

    def _load_state_tactical(self) -> None:
        state = self.state
        cells = getattr(state, "storm_cells", None)
        if cells is not None:
            self.set_storm_cells(list(cells or []))
        strikes = getattr(state, "lightning_strikes", None)
        if strikes is not None:
            self.set_lightning_strikes(list(strikes or []))
        risk = getattr(state, "spc_risk", None)
        if risk is not None:
            self.set_spc_risk(risk)
        polys = getattr(state, "spc_polygons", None)
        state_day = int(getattr(state, "spc_day", 1) or 1)
        state_product = str(getattr(state, "spc_product", "cat") or "cat")
        if (polys is not None and state_day == int(self.map_view.spc_day)
                and state_product == str(self.map_view.spc_product)):
            self.set_spc_polygons(list(polys or []))

    def _on_state_tactical_changed(self, *_args) -> None:
        if self._closed:
            return
        self._load_state_tactical()

    def _rebuild_cell_list(self, cells: list[StormCellTrack]) -> None:
        while self.cell_list_layout.count():
            item = self.cell_list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        if not cells:
            self.cell_card.setVisible(False)
            return
        for cell in cells[:6]:
            eta = f" · ETA {float(cell.eta_minutes):.0f}m" if cell.eta_minutes is not None else ""
            text = f"{cell.cell_id or 'CELL'} · {float(cell.peak_dbz):.0f} dBZ{eta}"
            btn = QPushButton(text)
            btn.setProperty("role", "row")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(
                f"{cell.cell_id} · echo top {float(cell.echo_top_km):.1f} km · "
                f"{_compass8(cell.heading_deg)} {float(cell.speed_mph):.0f} mph · click to inspect"
            )
            btn.clicked.connect(lambda _=False, c=cell: self._on_cell_selected(c))
            self.cell_list_layout.addWidget(btn)
        self.cell_card.setVisible(True)

    def _on_cell_selected(self, cell) -> None:
        place = getattr(self.state, "place", None)
        label = getattr(place, "label", "") if place is not None else ""
        if cell is None:
            self.map_view.select_cell(None)
            if hasattr(self, "cell_detail"):
                self.cell_detail.clear()
            self.inspector.set_hint("Live radar: click the map to inspect a location, a storm cell, or an alert polygon.")
            return
        self.map_view.select_cell(cell)
        if hasattr(self, "cell_detail"):
            self.cell_detail.set_cell(cell, label)
        self.inspector.set_storm_cell(cell, label)

    # ---- SPC outlook fetching --------------------------------------
    def _sync_spc_selectors(self) -> None:
        live = self.layer_mode == "live_radar"
        for widget in (self.spc_day_combo, self.spc_product_combo, self.toggle_spc,
                       self.toggle_cells, self.toggle_lightning):
            widget.setEnabled(live)
        if not live:
            self.toggle_spc.setToolTip(
                "Official SPC outlook polygons are available on the live radar layer; "
                "the archived replay has a fixed KTLX region."
            )
        else:
            self.toggle_spc.setToolTip("Show or hide official NOAA SPC convective outlook polygons (live radar map).")

    def _on_spc_selection_changed(self, *_args) -> None:
        day = self.spc_day_combo.currentData()
        product = self.spc_product_combo.currentData()
        if day is None or product is None:
            return
        self.map_view.set_spc_selection(int(day), str(product))
        if self.toggle_spc.isChecked() and self.layer_mode == "live_radar":
            self.map_view.set_spc_polygons([])
            self.refresh_spc()

    def refresh_spc(self) -> None:
        """Load the selected SPC outlook layer in a background worker."""
        if self._closed or self._spc_loading:
            return
        if _env_truthy("MIST_DISABLE_SPC"):
            return
        day = self.spc_day_combo.currentData()
        product = self.spc_product_combo.currentData()
        if day is None or product is None:
            return
        day, product = int(day), str(product)
        self._spc_request += 1
        request = self._spc_request
        self._spc_loading = True
        offline = bool(getattr(self.state, "offline", False))
        cache = getattr(self.state, "cache", None)
        runnable = _SpcRunnable(day, product, cache=cache, offline=offline)
        self._spc_runnable = runnable

        def done(rday: int, rproduct: str, polygons: list, req: int = request) -> None:
            try:
                self._on_spc_loaded(req, rday, rproduct, polygons)
            except RuntimeError:
                pass

        runnable.signals.done.connect(done)
        QThreadPool.globalInstance().start(runnable)

    def _on_spc_loaded(self, request: int, day: int, product: str, polygons: list) -> None:
        if self._closed or request != self._spc_request:
            return
        self._spc_loading = False
        self._spc_runnable = None
        cur_day = self.spc_day_combo.currentData()
        cur_product = self.spc_product_combo.currentData()
        if cur_day is None or cur_product is None:
            return
        if int(cur_day) != int(day) or str(cur_product) != str(product):
            return
        parsed = [poly for poly in (polygons or []) if isinstance(poly, SpcOutlookPolygon)]
        self._spc_status = {"state": "ok" if parsed else "empty", "day": day, "product": product,
                            "count": len(parsed)}
        self.set_spc_polygons(parsed)

    def _set_speed(self, factor: float) -> None:
        self._speed = max(0.25, float(factor))
        for mult, btn in self.speed_buttons.items():
            btn.setChecked(float(mult) == self._speed)
            _set_active(btn, float(mult) == self._speed)
        self._apply_play_timer_speed()

    def _apply_play_timer_speed(self) -> None:
        timer = getattr(self.state, "_play_timer", None)
        base = int(getattr(self.state, "PLAY_INTERVAL_MS", 700) or 700)
        speed = max(0.25, float(self._speed or 1.0))
        if timer is not None:
            try:
                timer.setInterval(max(80, int(base / speed)))
            except Exception:
                pass
        try:
            self._live_timer.setInterval(max(120, int(750 / speed)))
        except Exception:
            pass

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
        if mode == "live_radar" and self.toggle_spc.isChecked() and not self.map_view.spc_polygons:
            self.refresh_spc()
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
                "Radar: IEM NEXRAD / NOAA MRMS composite · Basemap: Esri World Dark Gray / OpenStreetMap · Alerts: NOAA NWS · dBZ, not rainfall rate."
            )
            self.gap_pill.setVisible(False)
            if not self._is_live_app():
                self._stop_live_playback()
                cached = []
                try:
                    from ...radar.live_tiles import load_cached_frames
                    cached = load_cached_frames(getattr(self.state, "cache", None))
                except Exception:
                    cached = []
                if cached:
                    self._live_frames = list(cached)
                    self._live_index = max(0, min(len(cached) - 1, self._live_index))
                    self.map_view.set_live_frames(self._live_frames, self._live_index)
                    self.map_view.set_live_status(
                        "CACHED RADAR · offline copy. Live radar needs online LIVE mode.", error=False)
                else:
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
        self.map_view.show_spc = bool(self.toggle_spc.isChecked()) if in_live else False
        self.map_view.show_cells = bool(self.toggle_cells.isChecked()) if in_live else False
        self.map_view.show_lightning = bool(self.toggle_lightning.isChecked()) if in_live else False
        self._sync_spc_selectors()

    def _apply_layer_toggles(self, *_args) -> None:
        self._sync_spc_selectors()
        if self.layer_mode != "live_radar":
            self.map_view.show_spc = False
            self.map_view.show_cells = False
            self.map_view.show_lightning = False
            self.map_view.update()
            return
        self.map_view.show_reflectivity = bool(self.toggle_reflectivity.isChecked())
        self.map_view.show_alerts = bool(self.toggle_alerts.isChecked())
        self.map_view.show_locations = bool(self.toggle_locations.isChecked())
        self.map_view.show_radar_sites = bool(self.toggle_radar_sites.isChecked())
        self.map_view.show_labels = bool(self.toggle_labels.isChecked())
        self.map_view.show_spc = bool(self.toggle_spc.isChecked())
        self.map_view.show_cells = bool(self.toggle_cells.isChecked())
        self.map_view.show_lightning = bool(self.toggle_lightning.isChecked())
        if not self.map_view.show_reflectivity:
            self.map_view._tile_images = {k: v for k, v in self.map_view._tile_images.items() if k[0] == "base"}
        if self.map_view.show_spc and not self.map_view.spc_polygons and not self._spc_loading:
            self.refresh_spc()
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
            cached = ("cached" in (frame.label or "").lower()
                      or "cached" in (frame.attribution or "").lower())
            self.live_time_label.setText(f"{frame.label or 'Live'} · {tag}")
            if cached:
                self.live_status_label.setText(
                    f"CACHED RADAR · OFFLINE COPY · {tag} · {n} frame(s) · saved from the last live request · dBZ, not rainfall rate"
                )
                self.live_status_label.setStyleSheet(f"color: {SEVERE_AMBER}; font-size: 11px;")
            else:
                self.live_status_label.setText(
                    f"LIVE RADAR · {tag} · {n} frame(s) · {n - self._live_index} to end · dBZ, not rainfall rate"
                )
                self.live_status_label.setStyleSheet(f"color: {AMBER if frame.is_forecast else MUTED}; font-size: 11px;")
            self.live_retry_btn.setVisible(bool(cached))
        elif self._live_loading:
            self.live_time_label.setText("LIVE RADAR · loading")
            self.live_status_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
            self.live_status_label.setText("Requesting live radar frame index from IEM NEXRAD…")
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
            self._apply_play_timer_speed()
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
        runnable = _LiveFramesRunnable(cache=getattr(self.state, "cache", None))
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
        cached = any("cached" in ((getattr(f, "label", "") or "").lower()
                                  + (getattr(f, "attribution", "") or "").lower()) for f in frames)
        self.map_view.set_live_status(
            "CACHED RADAR · offline copy from the last live request." if cached else "", error=False)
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
        cached = []
        try:
            from ...radar.live_tiles import load_cached_frames
            cached = load_cached_frames(getattr(self.state, "cache", None))
        except Exception:
            cached = []
        if cached:
            self.map_view.set_live_status(f"CACHED RADAR · offline copy ({message}).", error=False)
            self.set_live_frames(cached)
            return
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
        if self.layer_mode not in {"live_radar", "live"}:
            return
        if self.layer_mode == "live" and alert is None:
            # Alerts-only layer: clicking empty space restores the alert panel.
            self.inspector.set_alerts(self.state.alerts)
            return
        place = getattr(self.state, "place", None)
        try:
            from ...radar.live_tiles import bearing_deg, haversine_km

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
        if playing:
            self._apply_play_timer_speed()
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
        self._spc_request += 1
        self._spc_loading = False
        self._spc_runnable = None
        self._stop_live_playback()
        try:
            self._live_timer.stop()
        except Exception:
            pass
        if hasattr(self, "map_view"):
            self.map_view._invalidate_tile_fetch(clear_images=True)
        super().closeEvent(event)

    # ---- product, split pane and RHI ---------------------------------
    def set_product(self, product: str, *, _from_config: bool = False) -> None:
        text = str(product or "REF").strip().upper()
        self.product = text
        self.map_view.set_product(text)
        if hasattr(self, "legend"):
            self.legend.set_product(text)
        if hasattr(self, "colorbar"):
            self.colorbar.set_product(text)
        if hasattr(self, "product_combo"):
            self.product_combo.blockSignals(True)
            idx = self.product_combo.findData(text)
            if idx >= 0:
                self.product_combo.setCurrentIndex(idx)
            self.product_combo.blockSignals(False)
        if not _from_config:
            setter = getattr(self.state, "set_radar_product", None)
            current = getattr(self.state, "radar_product", None)
            current_text = str(getattr(current, "value", current) or "").upper()
            if callable(setter):
                if current_text != text:
                    setter(text)
            else:
                cfg = getattr(self.state, "config", None)
                if cfg is not None and hasattr(cfg, "radar_product"):
                    cfg.radar_product = text
        self.productChanged.emit(text)
        if getattr(self, "rhi_button", None) is not None and self.rhi_button.isChecked():
            self._update_rhi()

    def _on_product_combo(self, *_args) -> None:
        if not hasattr(self, "product_combo"):
            return
        data = str(self.product_combo.currentData() or "REF")
        if data != self.product:
            self.set_product(data)

    def set_split_pane(self, enabled: bool, left: str = "REF", right: str = "SRV", preset: str = "") -> None:
        left = str(left or "REF").upper()
        right = str(right or "SRV").upper()
        if enabled:
            self.map_view.set_split_products(left, right)
            self.split_controller.set_products(left, right, preset or ("custom" if not preset else preset))
            self.split_controller.set_enabled(True)
        else:
            self.map_view.set_split_products(None, None)
            self.split_controller.set_enabled(False)
        if hasattr(self, "split_combo"):
            self.split_combo.blockSignals(True)
            if not enabled:
                self.split_combo.setCurrentIndex(0)
            else:
                idx = self.split_combo.findData(preset or "")
                self.split_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.split_combo.blockSignals(False)

    def _on_split_combo(self, *_args) -> None:
        preset = str(self.split_combo.currentData() or "")
        if not preset:
            self.set_split_pane(False)
            return
        pair = self.split_controller.apply_preset(preset)
        if pair is not None:
            self.set_split_pane(True, pair[0], pair[1], preset)

    def _on_split_changed(self, pane) -> None:
        desired = (bool(pane.enabled), str(pane.left_product), str(pane.right_product),
                   str(getattr(pane, "preset", "") or ""))
        shared = getattr(self.state, "split_pane", None)
        setters = getattr(self.state, "set_split_pane", None)
        if shared is not None:
            try:
                shared.shared_bounds = pane.shared_bounds
                shared.crosshair_lat = pane.crosshair_lat
                shared.crosshair_lon = pane.crosshair_lon
                shared.active_frame_time = pane.active_frame_time
            except Exception:
                pass
        if callable(setters):
            current = None
            if shared is not None:
                current = (bool(shared.enabled), str(shared.left_product),
                           str(shared.right_product), str(getattr(shared, "preset", "") or ""))
            if current != desired:
                setters(*desired)
        else:
            cfg = getattr(self.state, "config", None)
            if cfg is not None and hasattr(cfg, "split_pane_enabled"):
                cfg.split_pane_enabled = desired[0]
                cfg.split_left_product = desired[1]
                cfg.split_right_product = desired[2]

    def _on_rhi_toggled(self, checked: bool) -> None:
        if checked:
            self.set_layer("replay")
        self.map_view.set_rhi_mode(bool(checked))
        if not checked:
            self.map_view.clear_rhi_transect()

    def _on_rhi_transect(self, transect) -> None:
        self.rhiTransectChanged.emit(transect)
        state_setter = getattr(self.state, "set_rhi_transect", None)
        if callable(state_setter):
            try:
                state_setter(transect)
            except Exception:
                pass
        self._update_rhi()

    def _update_rhi(self) -> None:
        transect = self.map_view.rhi_transect
        if transect is None:
            self.rhi_widget.set_slice(None)
            setter = getattr(self.state, "set_rhi_slice", None)
            if callable(setter):
                try:
                    setter(None)
                except Exception:
                    pass
            return
        transect.product = self.product
        vol = None
        try:
            vol = self.state.frame_volume()
        except Exception:
            vol = None
        rhi = compute_rhi(vol, transect, product=self.product)
        self.rhi_widget.set_slice(rhi)
        setter = getattr(self.state, "set_rhi_slice", None)
        if callable(setter):
            try:
                setter(rhi)
            except Exception:
                pass

    def _open_cell_in_storm_lab(self, cell) -> None:
        self.openCellInStormLab.emit(cell)

    def _on_settings_changed(self) -> None:
        target = getattr(self.state, "radar_product", None)
        target_text = str(getattr(target, "value", target) or "").upper()
        if target_text and target_text != self.product:
            self.set_product(target_text, _from_config=True)
        self.legend.update()
        self.map_view.update()
        if getattr(self, "rhi_button", None) is not None and self.rhi_button.isChecked():
            self._update_rhi()



__all__ = [
    "DbzColorBar",
    "DbzLegend",
    "InspectorPanel",
    "RadarMapView",
    "RadarRoomWorkspace",
    "STORM_CENTER",
    "composite_rgba",
    "geometry_to_path",
    "has_polygon_geometry",
    "SPLIT_PRESETS",
    "SplitPaneController",
    "RhiWidget",
    "compute_rhi",
    "sync_bounds",
]
