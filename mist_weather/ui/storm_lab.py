"""Storm Lab: live NEXRAD and historical replay volumes, slices, inspector and fallback.

Layout mirrors the atmospheric workstation: a command header with the radar
station and sweep selector, a viewport with tactical overlays, and a bottom
control deck (threshold, cut-plane, camera presets, colorbar and transport).
"""
from __future__ import annotations

import os
import time
import uuid

from PySide6.QtCore import QObject, QPointF, QRunnable, QThreadPool, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..contracts import (
    QUALITY_LABELS,
    AppMode,
    LightningStrike,
    LiveVolumeScan,
    RadarFrameRef,
    RadarSite,
    StormCellTrack,
    TimelineCursor,
    VolumeSample,
)
from ..radar.colormap import colorbar_stops_hex
from ..radar.pack import StormPack, sample_volume
from ..radar.storm_cells import StormCellTracker
from ..util import format_utc
from .theme import (
    ACCENT,
    ACCENT_WASH,
    BORDER_HAIRLINE,
    PANEL,
    PANEL_SHEEN_BOTTOM,
    SEVERE_AMBER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    role,
    tone,
)
from .widgets import Card, Pill, populate_location_combo, select_state_location

try:  # PySide6 is a hard dependency, but keep a clear error if OpenGL modules are absent.
    from ..render.gl_volume import VolumeRenderWidget
except Exception:  # pragma: no cover - only on a broken Qt install
    VolumeRenderWidget = None  # type: ignore

from ..render.fallback import FallbackSliceWidget


class _ReflowRows(QWidget):
    """Container that wraps its children into independent rows when width is tight."""

    def __init__(self, parent=None, *, h_spacing: int = 6, v_spacing: int = 6):
        super().__init__(parent)
        self._items: list[QWidget] = []
        self._h = int(h_spacing)
        self._v = int(v_spacing)
        self._sig: tuple | None = None
        self._busy = False
        self._rows_layout = QVBoxLayout(self)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(self._v)
        self._rows: list[QHBoxLayout] = []
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

    def add(self, widget: QWidget | None) -> None:
        if widget is None:
            return
        self._items.append(widget)
        self._reflow(force=True)

    def refresh(self) -> None:
        self._reflow(force=True)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reflow()

    def _clear_rows(self) -> None:
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            lay = item.layout()
            if lay is not None:
                while lay.count():
                    li = lay.takeAt(0)
                    w = li.widget()
                    if w is not None:
                        w.setParent(self)
                        w.hide()
            else:
                w = item.widget()
                if w is not None:
                    w.setParent(self)
                    w.hide()
        self._rows = []

    def _reflow(self, force: bool = False) -> None:
        if self._busy:
            return
        width = max(1, self.width())
        rows: list[list[QWidget]] = []
        cur: list[QWidget] = []
        used = 0
        for w in self._items:
            if bool(w.property("reflow_hidden")):
                continue
            need = max(24, min(int(w.sizeHint().width()), 230))
            if cur and used + need + self._h > width:
                rows.append(cur)
                cur = []
                used = 0
            cur.append(w)
            used += need + self._h
        if cur:
            rows.append(cur)
        sig = tuple(tuple(id(w) for w in row) for row in rows)
        if not force and sig == self._sig:
            return
        self._sig = sig
        self._busy = True
        try:
            self._clear_rows()
            for row in rows:
                row_lay = QHBoxLayout()
                row_lay.setContentsMargins(0, 0, 0, 0)
                row_lay.setSpacing(self._h)
                for w in row:
                    w.setParent(self)
                    row_lay.addWidget(w)
                    w.show()
                row_lay.addStretch(1)
                self._rows_layout.addLayout(row_lay)
                self._rows.append(row_lay)
            for w in self._items:
                if bool(w.property("reflow_hidden")):
                    if w.parent() is None:
                        w.setParent(self)
                    w.hide()
        finally:
            self._busy = False
        self.updateGeometry()


class ColorbarWidget(QWidget):
    """Full-width 10-75 dBZ dark-mode gradient bar with tick labels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(26)
        self.setMaximumHeight(28)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._threshold: float | None = None

    def set_threshold(self, dbz: float | None) -> None:
        self._threshold = dbz
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        bar_h = 11.0
        x0 = 4.0
        bw = max(20.0, w - 8.0)
        stops = colorbar_stops_hex()
        lo_dbz, hi_dbz = stops[0][0], stops[-1][0]
        grad = QLinearGradient(x0, 0, x0 + bw, 0)
        for dbz, hex_color in stops:
            t = (dbz - lo_dbz) / max(1e-6, hi_dbz - lo_dbz)
            grad.setColorAt(max(0.0, min(1.0, t)), QColor(hex_color))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(x0, 1.0, bw, bar_h), 2.5, 2.5)
        f = QFont(); f.setPointSize(7); f.setBold(True); p.setFont(f)
        p.setPen(QColor(TEXT_MUTED))
        for tick in (10, 20, 30, 40, 50, 60, 75):
            t = (tick - lo_dbz) / max(1e-6, hi_dbz - lo_dbz)
            tx = x0 + max(0.0, min(1.0, t)) * bw
            label = f"{tick} dBZ"
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(label)
            lx = max(0.0, min(w - tw - 1.0, tx - tw / 2.0))
            p.drawText(QPointF(lx, h - 3.0), label)
        if self._threshold is not None and lo_dbz <= self._threshold <= hi_dbz:
            t = (self._threshold - lo_dbz) / (hi_dbz - lo_dbz)
            tx = x0 + t * bw
            p.setPen(QColor("#eef4fb"))
            p.drawLine(QRectF(tx, 0.0, 0.0, bar_h + 1.0).topLeft(),
                       QRectF(tx, 0.0, 0.0, bar_h + 1.0).bottomLeft())
        p.end()


class StormInspector(QFrame):
    """Text route to the 3D sample: value, height, scan time, basis and source."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(18)

        left = QVBoxLayout()
        left.setSpacing(1)
        top = QHBoxLayout()
        top.setSpacing(8)
        cap = QLabel("DATA INSPECTOR")
        cap.setObjectName("sectionTitle")
        top.addWidget(cap)
        top.addStretch(1)
        self.quality_pill = Pill("NO SELECTION", "muted")
        top.addWidget(self.quality_pill)
        left.addLayout(top)
        self.title_label = QLabel("Select a point on the slice")
        self.title_label.setStyleSheet("font-size: 12px; font-weight: 700;")
        left.addWidget(self.title_label)
        self.value_label = QLabel("— dBZ")
        self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 750; color: {TEXT_PRIMARY};")
        left.addWidget(self.value_label)
        self.meta_label = QLabel("")
        self.meta_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        self.meta_label.setWordWrap(True)
        left.addWidget(self.meta_label)
        left.addStretch(1)
        lay.addLayout(left, 0)

        right = QVBoxLayout()
        right.setSpacing(3)
        self.derivation_label = QLabel("")
        self.derivation_label.setWordWrap(True)
        self.derivation_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.derivation_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        right.addWidget(self.derivation_label)
        self.source_label = QLabel("")
        self.source_label.setWordWrap(True)
        self.source_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.source_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        right.addWidget(self.source_label)
        right.addStretch(1)
        lay.addLayout(right, 1)

    def set_hint(self) -> None:
        self.quality_pill.set_state("NO SELECTION", "muted")
        self.title_label.setText("Select a point on the slice")
        self.value_label.setText("— dBZ")
        self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 750; color: {TEXT_PRIMARY};")
        self.meta_label.setText("Click the lit vertical slice to inspect value, height, scan time and quality. Drag the amber base line to move the slice.")
        self.derivation_label.setText(
            "Quality is carried through the whole pipeline. Measured = a radar gate occupies that voxel. "
            "Estimated by gridding = the mean of neighbouring gates, with no gate at that voxel. "
            "Outside coverage = unknown space, never clear air."
        )
        self.source_label.setText("Reflectivity in dBZ. Height is km above mean sea level. " + QUALITY_LABELS[0] + " is shown blank.")

    def set_missing(self, frame_ref) -> None:
        self.quality_pill.set_state("FRAME MISSING", "red")
        self.title_label.setText("No observation at this time")
        self.value_label.setText("No value")
        self.value_label.setStyleSheet("font-size: 22px; font-weight: 700; color: #ffb3b3;")
        self.meta_label.setText(
            f"Shared cursor: {frame_ref.label} UTC · {frame_ref.frame_id}. The previous scan is cleared, not kept as current."
        )
        self.derivation_label.setText(frame_ref.reason or "This frame is not in the offline pack. MIST does not fill the gap.")
        self.source_label.setText(f"Source ID: {frame_ref.source_id or frame_ref.frame_id} · not bundled in this compact pack.")

    def set_sample(self, sample: VolumeSample, frame_ref) -> None:
        if sample.dbz is None:
            self.quality_pill.set_state("OUTSIDE COVERAGE", "muted")
            self.title_label.setText("Outside sampled coverage")
            self.value_label.setText("No value")
            self.value_label.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {TEXT_SECONDARY};")
        elif sample.quality == "measured_gate":
            self.quality_pill.set_state("MEASURED AT RADAR GATE", "live")
            self.title_label.setText("Reflectivity at a radar gate")
            self.value_label.setText(f"{sample.dbz:.1f} dBZ")
            self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 750; color: {TEXT_PRIMARY};")
        else:
            self.quality_pill.set_state("ESTIMATED BY GRIDDING", "amber")
            self.title_label.setText("Reflectivity from a gridded estimate")
            self.value_label.setText(f"{sample.dbz:.1f} dBZ")
            self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 750; color: {SEVERE_AMBER};")
        stamp = format_utc(sample.scan_time, "%Y-%m-%d %H:%M:%S UTC")
        station = ""
        fid = sample.frame_id or ""
        if fid.startswith("live-") and len(fid.split("-")) > 1:
            station = fid.split("-")[1]
        site_note = f"{station} site" if station and station != "KTLX" else "KTLX 369 m site"
        self.meta_label.setText(
            f"{sample.lat:.4f}°N, {abs(sample.lon):.4f}°W · height {sample.z_km:.1f} km MSL\n"
            f"Scan: {stamp} · {sample.quality_label} · {getattr(frame_ref, 'label', '')}"
        )
        self.derivation_label.setText("How this value is derived: " + sample.derivation)
        contrib = f" · contributing scan {sample.contributing_scan}" if sample.contributing_scan else ""
        self.source_label.setText(
            f"Source ID: {sample.source_id or sample.frame_id}{contrib} · units dBZ · heights km MSL (4/3-Earth beam model, {site_note})."
        )


class _LiveSignals(QObject):
    done = Signal(object)
    error = Signal(str, str)


class _LiveWorker(QRunnable):
    def __init__(self, code: str, station: str, loader):
        super().__init__()
        self.code = code
        self.station = station
        self.loader = loader
        self.signals = _LiveSignals()

    def run(self) -> None:
        try:
            scan = self.loader(self.station)
        except Exception as exc:  # noqa: BLE001 - reported to the UI thread
            try:
                self.signals.error.emit(self.code, str(exc))
            except RuntimeError:
                pass
        else:
            try:
                self.signals.done.emit((self.code, self.station, scan))
            except RuntimeError:
                pass


class StormLabWorkspace(QWidget):
    """Storm Lab workspace: live NEXRAD or historical replay in one volume viewport."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.cinematic = False
        self._force_fallback = os.environ.get("MIST_NO_3D", "").strip().lower() in {"1", "true", "yes"}
        self._fallback_reason = "MIST_NO_3D is set; using the 2D slice fallback." if self._force_fallback else ""
        self._gl_failed = False
        self._closed = False

        # Live/historical state.
        self.live_volume: LiveVolumeScan | None = None
        self.live_station = "KTLX"
        self.live_status = "Not fetched"
        self.live_error = ""
        self._live_loading = False
        self._live_loading_station = ""
        self._live_active_code = ""
        self._live_workers: dict[str, _LiveWorker] = {}
        self._live_selection: tuple[float, float, float] | None = None
        self._historical_mode = True
        self._live_sites: list[RadarSite] = []
        self._suppress_source_signal = False
        self._suppress_site_signal = False
        self._suppress_transport = False
        self.threshold_dbz = 15.0
        self.slice_axis = "lat"
        self.elevation_km: float | None = None
        self._live_loader = self._default_live_loader
        self._playback_speed = 1.0
        self._play_interval_ms = 0
        self._flash_override_fps: float | None = None
        # Tactical overlays.
        self._tracker = StormCellTracker("KTLX")
        self._external_cells = False
        self._storm_cells: list[StormCellTrack] = []
        self._lightning_strikes: list[LightningStrike] = []
        self._lightning_flashes: list[tuple[float, float, float]] = []
        self._show_lightning = True
        self._show_cells = True

        self._build()
        self._wire_state()
        self._select_initial_view()
        self._apply_renderer_settings()
        self._init_sources()
        populate_location_combo(self.location_combo, self.state)
        self._sync_slice()
        self._sync_play_state()
        self._sync_transport()
        self._apply_responsive_layout()

        # Periodic renderer telemetry (FPS + GPU vs fallback).
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(500)
        self._telemetry_timer.timeout.connect(self._update_render_status)
        self._telemetry_timer.start()

        if self._is_live_state():
            QTimer.singleShot(300, self._auto_live_refresh)

    # ---- construction -------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)

        # ---- Top command header --------------------------------------
        header = QFrame()
        header.setObjectName("stormHeader")
        header.setStyleSheet(
            f"QFrame#stormHeader {{ background: {PANEL}; border: 1px solid {BORDER_HAIRLINE}; border-radius: 10px; }}"
        )
        hl = QVBoxLayout(header)
        hl.setContentsMargins(12, 8, 12, 8)
        hl.setSpacing(6)

        header_flow = _ReflowRows(h_spacing=6, v_spacing=6)
        self._header_flow = header_flow
        titles_wrap = QWidget()
        titles = QVBoxLayout(titles_wrap)
        titles.setContentsMargins(0, 0, 0, 0)
        titles.setSpacing(0)
        self.title_label = QLabel("STORM LAB 3D · KTLX")
        self.title_label.setStyleSheet(f"font-size: 13px; font-weight: 800; color: {TEXT_PRIMARY}; letter-spacing: 0.6px;")
        titles.addWidget(self.title_label)
        self.subtitle_label = QLabel("VOLUMETRIC CELL SCAN · VCP —")
        self.subtitle_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 600; letter-spacing: 0.5px;")
        titles.addWidget(self.subtitle_label)
        titles_wrap.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        header_flow.add(titles_wrap)

        loc_wrap = QWidget()
        loc_lay = QHBoxLayout(loc_wrap)
        loc_lay.setContentsMargins(0, 0, 0, 0)
        loc_lay.setSpacing(4)
        loc_label = QLabel("LOC")
        loc_label.setObjectName("small")
        loc_lay.addWidget(loc_label)
        self.location_combo = QComboBox()
        self.location_combo.setObjectName("stormLocationSwitcher")
        self.location_combo.setMinimumWidth(120)
        self.location_combo.setMinimumContentsLength(10)
        self.location_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.location_combo.setAccessibleName("Choose location for Storm Lab")
        self.location_combo.setToolTip("Switch the active location. Today, Radar Room and Storm Lab stay in sync.")
        self.location_combo.currentIndexChanged.connect(self._on_location_combo_changed)
        loc_lay.addWidget(self.location_combo)
        header_flow.add(loc_wrap)

        self.source_combo = QComboBox()
        self.source_combo.setToolTip("Choose the latest live NEXRAD volume or a historical storm replay.")
        self.source_combo.addItem("Live NEXRAD (latest scan)", "live")
        self.source_combo.addItem("Historical Storm Replays · KTLX 20 May 2013", "replay")
        self.source_combo.setMinimumWidth(130)
        self.source_combo.setMinimumContentsLength(14)
        self.source_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        header_flow.add(self.source_combo)
        self.site_combo = QComboBox()
        self.site_combo.setToolTip("Nearest WSR-88D radar sites for the active location. Pick one to load its latest volume.")
        self.site_combo.setMinimumWidth(110)
        self.site_combo.setMinimumContentsLength(10)
        self.site_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        header_flow.add(self.site_combo)

        self.timestep_label = QLabel("TIMESTEP: 12:15 PM MST (0m ago)")
        self.timestep_label.setStyleSheet(
            f"color: {TEXT_SECONDARY}; font-size: 10px; font-weight: 700; padding: 3px 8px; "
            "background: rgba(45,212,191,0.08); border: 1px solid rgba(45,212,191,0.25); border-radius: 5px;"
        )
        header_flow.add(self.timestep_label)

        self.mode_pill = Pill("HISTORICAL REPLAY", "amber")
        header_flow.add(self.mode_pill)
        self.render_pill = Pill("GPU", "muted")
        header_flow.add(self.render_pill)

        self.data_btn = QPushButton("Data View")
        self.data_btn.setProperty("role", "seg")
        self.data_btn.setProperty("active", "true")
        self.data_btn.setToolTip("Instrument colours and gridded estimates only. No illustrative clouds.")
        self.data_btn.clicked.connect(lambda: self.set_cinematic(False))
        header_flow.add(self.data_btn)
        self.cine_btn = QPushButton("Cinematic")
        self.cine_btn.setProperty("role", "seg")
        self.cine_btn.setToolTip("Adds atmospheric lighting and illustrative clouds. Clouds are labelled as not measured.")
        self.cine_btn.clicked.connect(lambda: self.set_cinematic(True))
        header_flow.add(self.cine_btn)
        self.view_pill = Pill("DATA VIEW", "muted")
        header_flow.add(self.view_pill)
        self.lightning_chip = QPushButton("LIGHTNING PULSES")
        self.lightning_chip.setProperty("role", "chip")
        self.lightning_chip.setCheckable(True)
        self.lightning_chip.setChecked(True)
        self.lightning_chip.setToolTip("Toggle lightning flash illumination on the volumetric storm and baseplate.")
        self.lightning_chip.toggled.connect(self.set_show_lightning)
        header_flow.add(self.lightning_chip)
        self.cones_chip = QPushButton("CELL CONES")
        self.cones_chip.setProperty("role", "chip")
        self.cones_chip.setCheckable(True)
        self.cones_chip.setChecked(True)
        self.cones_chip.setToolTip("Toggle tracked storm-cell motion vectors and forecast cones.")
        self.cones_chip.toggled.connect(self.set_show_cell_cones)
        header_flow.add(self.cones_chip)
        self.live_info_label = QLabel("Live scan: waiting for radar site")
        self.live_info_label.setObjectName("small")
        self.live_info_label.setWordWrap(False)
        self.live_info_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        header_flow.add(self.live_info_label)
        self.live_refresh_btn = QPushButton("Refresh live scan")
        self.live_refresh_btn.setProperty("role", "ghost")
        self.live_refresh_btn.setToolTip("Fetch the newest NEXRAD Level II volume from NOAA's public S3 mirror (background worker).")
        self.live_refresh_btn.clicked.connect(self.refresh_live)
        header_flow.add(self.live_refresh_btn)
        self.fallback_btn = QPushButton("Use 2D fallback")
        self.fallback_btn.setProperty("role", "ghost")
        self.fallback_btn.setToolTip("Force the QPainter 2D slice fallback, the same path used when OpenGL 3.3 is unavailable.")
        self.fallback_btn.clicked.connect(self._force_fallback_view)
        header_flow.add(self.fallback_btn)
        hl.addWidget(header_flow)
        root.addWidget(header)

        # ---- Viewport + live banner ----------------------------------
        right = QVBoxLayout()
        right.setSpacing(8)

        self.live_banner = QFrame()
        self.live_banner.setObjectName("liveBanner")
        self.live_banner.setStyleSheet(
            "QFrame#liveBanner { background: #22181a; border: 1px solid #8a5057; border-radius: 10px; }"
        )
        bl = QVBoxLayout(self.live_banner)
        bl.setContentsMargins(12, 6, 12, 6)
        bl.setSpacing(5)
        self.live_banner_label = QLabel("")
        self.live_banner_label.setWordWrap(True)
        self.live_banner_label.setStyleSheet("color: #ffd4d4; font-size: 12px; font-weight: 600;")
        bl.addWidget(self.live_banner_label)
        brow = QHBoxLayout()
        brow.setSpacing(6)
        self.banner_retry_btn = QPushButton("Retry")
        self.banner_retry_btn.setProperty("role", "ghost")
        self.banner_retry_btn.clicked.connect(self.refresh_live)
        brow.addWidget(self.banner_retry_btn)
        self.banner_next_site_btn = QPushButton("Next nearest radar")
        self.banner_next_site_btn.setProperty("role", "ghost")
        self.banner_next_site_btn.clicked.connect(self._on_banner_next_site)
        brow.addWidget(self.banner_next_site_btn)
        self.banner_composite_btn = QPushButton("Live 2D composite")
        self.banner_composite_btn.setProperty("role", "ghost")
        self.banner_composite_btn.setToolTip("Open Radar Room's keyless live radar composite for the active location.")
        self.banner_composite_btn.clicked.connect(self._on_banner_composite)
        brow.addWidget(self.banner_composite_btn)
        self.banner_fallback_btn = QPushButton("Use 2D fallback")
        self.banner_fallback_btn.setProperty("role", "ghost")
        self.banner_fallback_btn.clicked.connect(self._on_banner_fallback)
        brow.addWidget(self.banner_fallback_btn)
        brow.addStretch(1)
        bl.addLayout(brow)
        self.live_banner.setVisible(False)
        right.addWidget(self.live_banner)

        view_card = QFrame()
        view_card.setObjectName("card")
        view_card.setStyleSheet("QFrame#card { background: #08111c; border: 1px solid #1d2d40; border-radius: 12px; }")
        vl = QVBoxLayout(view_card)
        vl.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        self.gl_widget = None
        self.fallback_widget = FallbackSliceWidget()
        self.fallback_widget.pointPicked.connect(self._on_point_picked)
        self.fallback_widget.sliceFractionChanged.connect(self._on_view_slice_changed)
        self.stack.addWidget(self.fallback_widget)
        create_gl = VolumeRenderWidget is not None
        if self._force_fallback:
            create_gl = False
        try:
            from PySide6.QtGui import QGuiApplication
            if QGuiApplication.platformName() in {"offscreen", "minimal"}:
                create_gl = False
        except Exception:
            pass
        if create_gl:
            try:
                self.gl_widget = VolumeRenderWidget()
                self.gl_widget.pointPicked.connect(self._on_point_picked)
                self.gl_widget.sliceFractionChanged.connect(self._on_view_slice_changed)
                self.gl_widget.rendererFailed.connect(self._on_renderer_failed)
                self.stack.addWidget(self.gl_widget)
            except Exception as exc:  # pragma: no cover - depends on host GL
                self.gl_widget = None
                self._gl_failed = True
                self._fallback_reason = f"OpenGL widget could not be created: {exc}"
        else:
            self._gl_failed = True
            self._fallback_reason = "PySide6 OpenGL modules are not available."
        vl.addWidget(self.stack)
        right.addWidget(view_card, 1)
        root.addLayout(right, 1)

        # ---- Bottom control deck (directly below viewport) -----------
        deck = QFrame()
        deck.setObjectName("stormDeck")
        deck.setStyleSheet(
            f"QFrame#stormDeck {{ background: {PANEL_SHEEN_BOTTOM}; border: 1px solid {BORDER_HAIRLINE}; border-radius: 10px; }}"
        )
        dl = QVBoxLayout(deck)
        dl.setContentsMargins(12, 8, 12, 8)
        dl.setSpacing(6)

        self._controls_grid = QGridLayout()
        self._controls_grid.setContentsMargins(0, 0, 0, 0)
        self._controls_grid.setHorizontalSpacing(14)
        self._controls_grid.setVerticalSpacing(6)
        self._controls_host = QWidget()
        self._controls_host.setLayout(self._controls_grid)
        self._controls_blocks: list[QWidget] = []
        self._controls_cols = -1
        # dBZ threshold.
        thr_col = QVBoxLayout()
        thr_col.setSpacing(2)
        thr_top = QHBoxLayout()
        thr_lbl = QLabel("dBZ ISOSURFACE THRESHOLD")
        thr_lbl.setObjectName("small")
        thr_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 9px; font-weight: 700; letter-spacing: 0.5px;")
        thr_top.addWidget(thr_lbl)
        thr_top.addStretch(1)
        self.threshold_label = QLabel("15 dBZ")
        self.threshold_label.setStyleSheet(f"color: {ACCENT}; font-weight: 800; font-size: 11px;")
        thr_top.addWidget(self.threshold_label)
        thr_col.addLayout(thr_top)
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(15, 75)
        self.threshold_slider.setValue(15)
        self.threshold_slider.setToolTip("Hide echoes weaker than this dBZ threshold in both GPU and 2D views.")
        self.threshold_slider.valueChanged.connect(self._on_threshold)
        self.threshold_slider.setMinimumWidth(180)
        thr_col.addWidget(self.threshold_slider)
        thr_wrap = QWidget()
        thr_wrap.setLayout(thr_col)
        thr_wrap.setMinimumWidth(150)
        thr_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._controls_blocks.append(thr_wrap)

        # Cut-plane / RHI.
        cut_col = QVBoxLayout()
        cut_col.setSpacing(2)
        cut_top = QHBoxLayout()
        cut_lbl = QLabel("CUT-PLANE ELEVATION / RHI")
        cut_lbl.setObjectName("small")
        cut_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 9px; font-weight: 700; letter-spacing: 0.5px;")
        self._cut_caption = cut_lbl
        cut_top.addWidget(cut_lbl)
        cut_top.addStretch(1)
        self.slice_axis_combo = QComboBox()
        self.slice_axis_combo.addItem("Latitude cut (E–W)", "lat")
        self.slice_axis_combo.addItem("Longitude cut (N–S)", "lon")
        self.slice_axis_combo.setToolTip("Choose an east-west RHI-style plane at a latitude or a north-south plane at a longitude.")
        self.slice_axis_combo.currentIndexChanged.connect(self._on_axis_changed)
        cut_top.addWidget(self.slice_axis_combo)
        self.slice_axis_label = QLabel("Latitude")
        self.slice_axis_label.setObjectName("small")
        self.slice_axis_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        # Redundant with the axis combo text ("Latitude cut (E–W)"); hidden to fit the deck.
        self.slice_axis_label.setVisible(False)
        cut_top.addWidget(self.slice_axis_label)
        self.slice_label = QLabel("35.340°N")
        self.slice_label.setStyleSheet(f"color: {ACCENT}; font-weight: 800; font-size: 11px;")
        cut_top.addWidget(self.slice_label)
        cut_col.addLayout(cut_top)
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setRange(0, 1000)
        self.slice_slider.setToolTip("Move the vertical cross-section cut plane through the storm.")
        self.slice_slider.valueChanged.connect(self._on_slice_slider)
        self.slice_slider.setMinimumWidth(180)
        cut_col.addWidget(self.slice_slider)
        cut_wrap = QWidget()
        cut_wrap.setLayout(cut_col)
        cut_wrap.setMinimumWidth(220)
        cut_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._controls_blocks.append(cut_wrap)

        # Elevation lock.
        elev_col = QVBoxLayout()
        elev_col.setSpacing(2)
        elev_top = QHBoxLayout()
        self.elevation_lock_btn = QPushButton("Lock elevation slice")
        self.elevation_lock_btn.setProperty("role", "chip")
        self.elevation_lock_btn.setCheckable(True)
        self.elevation_lock_btn.setToolTip("Show a horizontal constant-altitude reference plane at the elevation below.")
        self.elevation_lock_btn.toggled.connect(self._on_elevation_lock)
        elev_top.addWidget(self.elevation_lock_btn)
        self.elevation_label = QLabel("off")
        self.elevation_label.setObjectName("small")
        elev_top.addWidget(self.elevation_label)
        elev_top.addStretch(1)
        elev_col.addLayout(elev_top)
        self.elevation_slider = QSlider(Qt.Horizontal)
        self.elevation_slider.setRange(5, 180)
        self.elevation_slider.setValue(30)
        self.elevation_slider.setToolTip("Constant-altitude plane in km MSL. Moving it turns the elevation lock on.")
        self.elevation_slider.valueChanged.connect(self._on_elevation_slider)
        elev_col.addWidget(self.elevation_slider)
        elev_wrap = QWidget()
        elev_wrap.setLayout(elev_col)
        elev_wrap.setMinimumWidth(140)
        elev_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._controls_blocks.append(elev_wrap)

        # Renderer readout.
        rend_col = QVBoxLayout()
        rend_col.setSpacing(2)
        self.renderer_label = QLabel("RENDERER: STARTING")
        self.renderer_label.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 11px; font-weight: 800; letter-spacing: 0.4px;")
        rend_col.addWidget(self.renderer_label)
        self.render_status = QLabel("Rendering: starting OpenGL 3.3…")
        self.render_status.setObjectName("small")
        self.render_status.setWordWrap(True)
        self.render_status.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        rend_col.addWidget(self.render_status)
        rend_wrap = QWidget()
        rend_wrap.setLayout(rend_col)
        rend_wrap.setMinimumWidth(140)
        rend_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._controls_blocks.append(rend_wrap)
        dl.addWidget(self._controls_host)

        # Camera presets + Data/Cinematic view row.
        cam_flow = _ReflowRows(h_spacing=5, v_spacing=5)
        self._cam_flow = cam_flow
        cam_lbl = QLabel("CAMERA")
        cam_lbl.setObjectName("small")
        cam_lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 9px; font-weight: 700;")
        cam_flow.add(cam_lbl)
        self.camera_buttons: dict[str, QPushButton] = {}
        for key, label in (
            ("perspective", "PERSPECTIVE"),
            ("north", "NORTH"),
            ("west", "WEST"),
            ("vertical", "VERTICAL CROSS-SECTION"),
            ("orbit_lock", "ORBIT LOCK"),
        ):
            b = QPushButton(label)
            b.setProperty("role", "seg")
            b.setProperty("active", "true" if key == "perspective" else "false")
            b.setToolTip({
                "perspective": "Perspective orbit camera.",
                "north": "Look north across the volume from the south.",
                "west": "Look west across the volume from the east.",
                "vertical": "RHI vertical cross-section view with GL cut-plane clip.",
                "orbit_lock": "Lock to the orbit camera preset.",
            }[key])
            b.clicked.connect(lambda _=False, k=key: self._preset(k))
            cam_flow.add(b)
            self.camera_buttons[key] = b
        # Legacy controls kept for API compatibility.
        self.reset_btn = QPushButton("Reset view")
        self.reset_btn.setProperty("role", "ghost")
        self.reset_btn.setToolTip("Reset the camera (double-click the view also resets it).")
        self.reset_btn.clicked.connect(self._reset_view)
        cam_flow.add(self.reset_btn)
        self.pitch_label = QLabel("24°")
        self.pitch_label.setObjectName("small")
        cam_flow.add(self.pitch_label)
        self.pitch_slider = QSlider(Qt.Horizontal)
        self.pitch_slider.setRange(4, 84)
        self.pitch_slider.setValue(24)
        self.pitch_slider.setFixedWidth(90)
        self.pitch_slider.setToolTip("Raise or lower the camera angle above the storm.")
        self.pitch_slider.valueChanged.connect(self._on_pitch)
        cam_flow.add(self.pitch_slider)
        dl.addWidget(cam_flow)

        # Full-width 10-75 dBZ colorbar.
        self.colorbar = ColorbarWidget()
        dl.addWidget(self.colorbar)

        # Transport bar.
        transport = QHBoxLayout()
        transport.setSpacing(6)
        self.play_btn = QPushButton("Play")
        self.play_btn.setProperty("role", "ghost")
        self.play_btn.setFixedWidth(64)
        self.play_btn.setToolTip("Play or pause the shared radar timeline.")
        self.play_btn.clicked.connect(self._on_play_clicked)
        transport.addWidget(self.play_btn)
        self.speed_buttons: dict[float, QPushButton] = {}
        for mult in (1.0, 2.0, 5.0, 10.0):
            sb = QPushButton(f"{int(mult)}x")
            sb.setProperty("role", "seg")
            sb.setProperty("active", "true" if mult == 1.0 else "false")
            sb.setFixedWidth(34)
            sb.setToolTip(f"Playback speed {int(mult)}x.")
            sb.clicked.connect(lambda _=False, m=mult: self.set_playback_speed(m))
            transport.addWidget(sb)
            self.speed_buttons[mult] = sb
        self.transport_time_label = QLabel("—")
        self.transport_time_label.setObjectName("small")
        self.transport_time_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")
        transport.addSpacing(6)
        transport.addWidget(self.transport_time_label)
        self.timeline_slider = QSlider(Qt.Horizontal)
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.setToolTip("Scrub the shared radar timeline.")
        self.timeline_slider.valueChanged.connect(self._on_transport_slider)
        transport.addWidget(self.timeline_slider, 1)
        self.transport_end_label = QLabel("")
        self.transport_end_label.setObjectName("small")
        self.transport_end_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        transport.addWidget(self.transport_end_label)
        dl.addLayout(transport)

        # Legacy labels for pack/status kept on the deck for API compatibility.
        pack = self.state.pack
        self.pack_label = QLabel(
            f"KTLX · 20 May 2013 · Moore, OK · "
            f"{len([f for f in pack.frames if not f.missing])} scans + {len([f for f in pack.frames if f.missing])} explicit gap · "
            f"{pack.pack_bytes / 1e6:.2f} MB"
        )
        self.pack_label.setObjectName("small")
        self.pack_label.setVisible(False)
        dl.addWidget(self.pack_label)

        self.deck = deck
        self.controls = deck
        self.controls_body = deck
        root.addWidget(deck)

        self.inspector = StormInspector()
        root.addWidget(self.inspector)
        self.setFocusPolicy(Qt.StrongFocus)

        # Control wiring.
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.site_combo.currentIndexChanged.connect(self._on_site_changed)

    def _wire_state(self) -> None:
        self.state.cursorChanged.connect(self._on_cursor_changed)
        self.state.sliceChanged.connect(self._sync_slice)
        self.state.selectionChanged.connect(self._sync_selection)
        self.state.playingChanged.connect(lambda _p: self._sync_play_state())
        if hasattr(self.state, "snapshotChanged"):
            self.state.snapshotChanged.connect(self._on_place_changed)
        for sig_name in ("locationsChanged", "configChanged", "appModeChanged"):
            sig = getattr(self.state, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(self._refresh_location_combo)
                except Exception:
                    pass
        if hasattr(self.state, "liveVolumeChanged"):
            try:
                self.state.liveVolumeChanged.connect(self._on_state_live_volume)
            except Exception:
                pass

    # ---- responsive layout -------------------------------------------
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_responsive_layout()

    def _reflow_controls(self, cols: int) -> None:
        grid = getattr(self, "_controls_grid", None)
        blocks = getattr(self, "_controls_blocks", None)
        if grid is None or not blocks:
            return
        cols = max(1, int(cols))
        if cols == getattr(self, "_controls_cols", -1):
            return
        self._controls_cols = cols
        while grid.count():
            grid.takeAt(0)
        for c in range(4):
            grid.setColumnStretch(c, 0)
        for i, blk in enumerate(blocks):
            r, c = divmod(i, cols)
            grid.addWidget(blk, r, c)
        if cols >= 4:
            for c, s in enumerate((4, 8, 4, 5)):
                grid.setColumnStretch(c, s)
        else:
            grid.setColumnStretch(0, 3)
            grid.setColumnStretch(1, 2)

    def _apply_responsive_layout(self) -> None:
        w = int(self.width())
        h = int(self.height())
        if w <= 0:
            return
        narrow = w < 950
        for attr, visible in (
            ("subtitle_label", not narrow),
            ("timestep_label", not narrow),
            ("view_pill", not narrow),
            ("live_info_label", not narrow),
            ("render_pill", not narrow),
            ("reset_btn", not narrow),
            ("pitch_label", not narrow),
            ("pitch_slider", not narrow),
            ("_cut_caption", not narrow),
            ("slice_axis_label", not narrow),
        ):
            wdg = getattr(self, attr, None)
            if wdg is None:
                continue
            wdg.setProperty("reflow_hidden", not visible)
            if wdg.parent() is None and not visible:
                # Hide unparented optionals now; the flow reparents them safely.
                wdg.setVisible(False)
            elif wdg.isHidden() == bool(visible):
                wdg.setVisible(bool(visible))
        for attr, max_w, min_w in (
            ("location_combo", 150 if narrow else 16777215, 120 if narrow else 150),
            ("source_combo", 160 if narrow else 16777215, 130 if narrow else 190),
            ("site_combo", 130 if narrow else 16777215, 110 if narrow else 150),
        ):
            wdg = getattr(self, attr, None)
            if wdg is None:
                continue
            policy = (QComboBox.AdjustToMinimumContentsLengthWithIcon if narrow
                      else QComboBox.AdjustToContents)
            if wdg.sizeAdjustPolicy() != policy:
                wdg.setSizeAdjustPolicy(policy)
            if wdg.maximumWidth() != max_w:
                wdg.setMaximumWidth(max_w)
            if wdg.minimumWidth() != min_w:
                wdg.setMinimumWidth(min_w)
        flow = getattr(self, "_header_flow", None)
        if flow is not None:
            flow.refresh()
        cam = getattr(self, "_cam_flow", None)
        if cam is not None:
            cam.refresh()
        self._reflow_controls(4 if w >= 1050 else 2)
        if h > 0:
            insp = getattr(self, "inspector", None)
            show_insp = h >= 620
            if insp is not None and insp.isHidden() == bool(show_insp):
                insp.setVisible(bool(show_insp))

    # ---- state/mode helpers ------------------------------------------
    def _is_live_state(self) -> bool:
        mode = getattr(self.state, "app_mode", None)
        is_live = mode == AppMode.LIVE or getattr(mode, "value", None) == "live"
        if not is_live:
            return False
        if bool(getattr(self.state, "offline", False)):
            return False
        place = getattr(self.state, "place", None)
        if place is None or bool(getattr(place, "sample", False)):
            return False
        return True

    def _load_sites(self) -> list[RadarSite]:
        sites = getattr(self.state, "radar_sites", None)
        if sites:
            return list(sites)[:3]
        place = getattr(self.state, "place", None)
        if place is not None:
            try:
                from ..providers.places import nearest_radar_sites
                found = nearest_radar_sites(place.lat, place.lon, limit=3)
                if found:
                    return list(found)[:3]
            except Exception:
                pass
            return [RadarSite("KTLX", "KTLX (fallback site)", 35.333, -97.278, 369.0, "OK")]
        return [RadarSite("KTLX", "KTLX", 35.333, -97.278, 369.0, "OK")]

    def _init_sources(self) -> None:
        live = self._is_live_state()
        self._historical_mode = not live
        self._live_sites = self._load_sites()
        self.site_combo.blockSignals(True)
        self.site_combo.clear()
        for idx, site in enumerate(self._live_sites):
            dist = f" · {site.distance_km:.0f} km" if site.distance_km is not None else ""
            self.site_combo.addItem(f"{site.station_id} · {site.name}{dist}", site.station_id)
        if not self._live_sites:
            self.site_combo.addItem("KTLX · Oklahoma City", "KTLX")
        self.site_combo.setCurrentIndex(0)
        self.live_station = str(self.site_combo.currentData() or "KTLX")
        self.site_combo.blockSignals(False)
        self._tracker = StormCellTracker(self.live_station)
        self._suppress_source_signal = True
        self.source_combo.setCurrentIndex(0 if live else 1)
        self._suppress_source_signal = False
        self._apply_source_mode()
        if live:
            self.live_info_label.setText(f"Live NEXRAD: waiting to fetch {self.live_station}…")
        else:
            self.live_info_label.setText("Historical replay selected · live NEXRAD fetch idle")
        self._sync_frame()

    def _apply_source_mode(self) -> None:
        if self._historical_mode:
            self.mode_pill.set_state("HISTORICAL REPLAY", "amber")
            self.live_refresh_btn.setText("Refresh live scan")
        else:
            self.mode_pill.set_state(f"LIVE NEXRAD · {self.live_station}", "live" if self.live_volume else "amber")
        label = "HISTORICAL REPLAY" if self._historical_mode else "LIVE NEXRAD"
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_mode_label"):
                w.set_mode_label(label)
        self._refresh_header()

    def _refresh_header(self) -> None:
        station = self.live_station if not self._historical_mode else "KTLX"
        self.title_label.setText(f"STORM LAB 3D · {station}")
        vcp = None
        if not self._historical_mode and self.live_volume is not None:
            vcp = self.live_volume.vcp
        elif self._historical_mode:
            vol = self._current_volume()
            try:
                vcp = vol.scan.vcp if vol is not None else None
            except Exception:
                vcp = None
        self.subtitle_label.setText(f"VOLUMETRIC CELL SCAN · VCP-{vcp if vcp is not None else '—'}")
        # Timestep badge from the active frame / live scan.
        stamp = "—"
        ago = ""
        if not self._historical_mode and self.live_volume is not None:
            scan_time = getattr(self.live_volume, "scan_time", None)
            if scan_time is not None:
                stamp = format_utc(scan_time, "%I:%M %p UTC").lstrip("0")
                try:
                    from datetime import datetime, timezone
                    now = datetime.now(timezone.utc)
                    dt = scan_time if scan_time.tzinfo else scan_time.replace(tzinfo=timezone.utc)
                    mins = max(0, int((now - dt).total_seconds() // 60))
                    ago = f" ({mins}m ago)"
                except Exception:
                    ago = ""
        elif self._historical_mode:
            cur = self.state.cursor.current()
            if cur is not None and cur.time is not None:
                stamp = format_utc(cur.time, "%I:%M %p UTC").lstrip("0")
                ago = f" ({cur.label} UTC)" if getattr(cur, "label", "") else ""
        self.timestep_label.setText(f"TIMESTEP: {stamp}{ago}")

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

    def _on_place_changed(self) -> None:
        if self._closed:
            return
        self._refresh_location_combo()
        # A new place has new nearest radars, even while offline or in replay.
        self._live_sites = self._load_sites()
        self.site_combo.blockSignals(True)
        self.site_combo.clear()
        for site in self._live_sites:
            dist = f" · {site.distance_km:.0f} km" if site.distance_km is not None else ""
            self.site_combo.addItem(f"{site.station_id} · {site.name}{dist}", site.station_id)
        self.site_combo.setCurrentIndex(0)
        new_site = str(self.site_combo.currentData() or self.live_station)
        self.site_combo.blockSignals(False)
        changed = new_site != self.live_station
        self.live_station = new_site
        self._tracker = StormCellTracker(self.live_station)
        self._retrack_current_frame()
        if not self._is_live_state():
            # Keep offline/replay content as-is; only the nearest-site list moves.
            self._refresh_header()
            return
        if not self._historical_mode and (changed or self.live_volume is not None):
            self.live_volume = None
            self._live_selection = None
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
                    w.set_selected_point(None, None, None)
            self.live_info_label.setText(f"Location changed · refresh {self.live_station}")
            self.inspector.set_hint()
            self.refresh_live()

    def _on_source_changed(self, _index: int) -> None:
        if self._suppress_source_signal:
            return
        mode = self.source_combo.currentData() or "replay"
        if mode == "replay":
            self._historical_mode = True
            self._tracker.reset()
            self.live_banner.setVisible(False)
            self.live_info_label.setText("Historical replay selected · shared cursor controls the scans")
            self._apply_source_mode()
            self._sync_frame()
        else:
            self._historical_mode = False
            self._apply_source_mode()
            if not self._is_live_state():
                self._show_live_error("Live NEXRAD needs online LIVE mode. Switch to LIVE and choose a real location, or use Historical Storm Replays.", "offline")
                return
            if self.live_volume is not None:
                self._apply_live_volume(self.live_volume)
            else:
                self.refresh_live()

    def _on_site_changed(self, _index: int) -> None:
        if self._suppress_site_signal:
            return
        station = str(self.site_combo.currentData() or "").upper()
        if not station:
            return
        self.live_station = station
        self._tracker = StormCellTracker(station)
        self.live_volume = None
        self._live_selection = None
        if self._historical_mode:
            # Choosing a radar site is a live action: switch from replay only when LIVE is possible.
            if not self._is_live_state():
                self._refresh_header()
                return
            self._historical_mode = False
            self._suppress_source_signal = True
            self.source_combo.setCurrentIndex(0)
            self._suppress_source_signal = False
            self.live_banner.setVisible(False)
            self.live_info_label.setText(f"Live NEXRAD: fetching {self.live_station}…")
        self._apply_source_mode()
        if self._is_live_state():
            self.refresh_live()

    # ---- live fetch ---------------------------------------------------
    def _default_live_loader(self, station: str) -> LiveVolumeScan:
        from ..radar.live_nexrad import fetch_live_volume

        site = next((s for s in self._live_sites if s.station_id.upper() == station.upper()), None)
        return fetch_live_volume(station, site=site)

    def _auto_live_refresh(self) -> None:
        if self._closed or not self._is_live_state():
            return
        if os.environ.get("MIST_DISABLE_LIVE_RADAR", "").strip().lower() in {"1", "true", "yes"}:
            return
        if self.live_volume is None and not self._live_loading and not self.live_error:
            self.refresh_live()

    def refresh_live(self) -> None:
        """Fetch the latest live NEXRAD volume off the UI thread."""
        if self._closed:
            return
        if not self._is_live_state():
            self._show_live_error(
                "Live NEXRAD needs online LIVE mode. Switch to LIVE and choose a real location, or use Historical Storm Replays.",
                "offline",
            )
            return
        station = self.live_station or "KTLX"
        if self._live_loading and station == self._live_loading_station:
            return
        self._live_loading = True
        self._live_loading_station = station
        self._live_active_code = ""
        self.live_error = ""
        self.live_status = "loading"
        self._historical_mode = False
        self._suppress_source_signal = True
        self.source_combo.setCurrentIndex(0)
        self._suppress_source_signal = False
        self.live_banner.setVisible(False)
        self.mode_pill.set_state(f"LIVE NEXRAD · {station} · LOADING", "amber")
        self.live_info_label.setText(f"Fetching latest {station} Level II volume from NOAA S3…")
        self._refresh_header()
        # In the merged app, state.refresh_radar fetches the live volume and
        # reports liveVolumeChanged; use it unless a test/custom loader is set.
        merged_refresh = getattr(self.state, "refresh_radar", None)
        if (callable(merged_refresh) and hasattr(self.state, "live_volume")
                and bool(getattr(self.state, "location_configured", True))
                and self._live_loader == self._default_live_loader):
            try:
                merged_refresh()
            except Exception as exc:  # noqa: BLE001
                self._show_live_error(str(exc), "network")
            return
        code = uuid.uuid4().hex[:10]
        self._live_active_code = code
        worker = _LiveWorker(code, station, self._live_loader)
        self._live_workers[code] = worker

        def done(payload, c=code):
            try:
                self._live_worker_done(c, payload)
            except RuntimeError:
                pass

        def failed(c, message):
            try:
                self._live_worker_failed(c, message)
            except RuntimeError:
                pass

        worker.signals.done.connect(done)
        worker.signals.error.connect(failed)
        QThreadPool.globalInstance().start(worker)

    def _live_worker_done(self, code: str, payload) -> None:
        self._live_workers.pop(code, None)
        if self._closed or code != self._live_active_code:
            return
        self._live_active_code = ""
        if self._historical_mode:
            self._live_loading = False
            self._live_loading_station = ""
            return
        _, station, scan = payload
        if station != self.live_station:
            self._live_loading = False
            self._live_loading_station = ""
            return
        if not isinstance(scan, LiveVolumeScan):
            self._show_live_error("Radar loader returned no usable volume.", "decode_failed")
            return
        self._apply_live_volume(scan)

    def _live_worker_failed(self, code: str, message: str) -> None:
        self._live_workers.pop(code, None)
        if self._closed or code != self._live_active_code:
            return
        self._live_active_code = ""
        if self._historical_mode:
            self._live_loading = False
            self._live_loading_station = ""
            return
        self._show_live_error(message, "decode_failed")

    def _apply_live_volume(self, scan: LiveVolumeScan) -> None:
        self.live_volume = scan
        self.live_status = "ok"
        self.live_error = ""
        self._live_loading = False
        self._live_loading_station = ""
        self._live_active_code = ""
        self._historical_mode = False
        if scan.station_id:
            self.live_station = scan.station_id.upper()
        self._suppress_source_signal = True
        self.source_combo.setCurrentIndex(0)
        self._suppress_source_signal = False
        self._suppress_site_signal = True
        idx = self.site_combo.findData(self.live_station)
        if idx >= 0:
            self.site_combo.setCurrentIndex(idx)
        self._suppress_site_signal = False
        self.live_banner.setVisible(False)
        self._apply_source_mode()
        self._apply_renderer_settings()
        vol = scan.volume
        for w in (self.gl_widget, self.fallback_widget):
            if w is None:
                continue
            w.set_volume(vol)
            w.set_slice_fraction(self.state.slice_fraction)
            w.set_selected_point(None, None, None)
        self.inspector.set_hint()
        stamp = format_utc(scan.scan_time, "%Y-%m-%d %H:%M:%S UTC")
        vcp = f"VCP {scan.vcp}" if scan.vcp is not None else "VCP —"
        detail = f" · {scan.detail}" if scan.detail else ""
        self.live_info_label.setText(f"{self.live_station} · {stamp} · {vcp} · LIVE{detail}")
        self.mode_pill.set_state(f"LIVE NEXRAD · {self.live_station}", "live")
        self._update_cells_for_volume(vol, scan.scan_time)
        self._refresh_header()
        self._sync_transport()
        self._update_render_status()
        self._try_emit_status(f"Live NEXRAD volume loaded: {self.live_station} {stamp}.")

    def set_live_volume(self, scan: LiveVolumeScan) -> None:
        """Test/UI hook: inject a decoded live volume without network access."""
        self._apply_live_volume(scan)

    def _show_live_error(self, message: str, kind: str = "decode_failed") -> None:
        self._live_loading = False
        self._live_loading_station = ""
        self._live_active_code = ""
        self.live_status = "error"
        self.live_error = message
        self.live_volume = None
        self._live_selection = None
        self._historical_mode = False
        self._suppress_source_signal = True
        self.source_combo.setCurrentIndex(0)
        self._suppress_source_signal = False
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None:
                w.set_volume(None)
                w.set_selected_point(None, None, None)
        self.live_banner_label.setText(f"LIVE NEXRAD UNAVAILABLE — {message}")
        self.banner_next_site_btn.setEnabled(len(self._live_sites) > 1 or self.site_combo.count() > 1)
        self.banner_fallback_btn.setEnabled(True)
        self.banner_retry_btn.setEnabled(True)
        self.live_banner.setVisible(True)
        self.mode_pill.set_state("LIVE NEXRAD · NO DATA", "amber")
        self.live_info_label.setText(f"No live scan for {self.live_station} — retry, choose the next nearest radar, or use the live 2D composite.")
        self.inspector.set_hint()
        self.set_storm_cells([])
        self._update_render_status()
        self._refresh_header()
        self._try_emit_status(f"Live NEXRAD unavailable: {message}")

    def set_live_error(self, message: str, kind: str = "decode_failed") -> None:
        """Test/UI hook: show the honest live-error state without network access."""
        self._show_live_error(message, kind)

    def _on_banner_retry(self) -> None:
        self.refresh_live()

    def _on_banner_next_site(self) -> None:
        count = self.site_combo.count()
        if count <= 1:
            self._try_emit_status("No alternate radar site is configured for this location.")
            return
        next_idx = (self.site_combo.currentIndex() + 1) % count
        self.site_combo.setCurrentIndex(next_idx)  # wired handler refreshes

    def _on_banner_fallback(self) -> None:
        if self._active_view() is not self.fallback_widget:
            self._force_fallback_view()
        else:
            self._update_render_status()

    def _on_banner_composite(self) -> None:
        self._try_emit_status("Opening Radar Room live composite for the active location.")
        setter = getattr(self.state, "set_workspace", None)
        if callable(setter):
            setter("radar")

    def _on_state_live_volume(self) -> None:
        if self._closed:
            return
        if self._historical_mode or not self._is_live_state():
            self._live_loading = False
            self._live_loading_station = ""
            return
        scan = getattr(self.state, "live_volume", None)
        if isinstance(scan, LiveVolumeScan):
            self._apply_live_volume(scan)
        elif scan is None:
            status = str(getattr(self.state, "live_volume_status", "") or "")
            if self._live_loading or (status and ("unavailable" in status.lower() or "fail" in status.lower())):
                self._show_live_error(status or "Live volume unavailable", "network")

    def _try_emit_status(self, message: str) -> None:
        sig = getattr(self.state, "statusMessage", None)
        if sig is not None:
            try:
                sig.emit(message)
            except Exception:
                pass

    # ---- active view helpers -----------------------------------------
    def _active_view(self):
        return self.stack.currentWidget()

    def _select_initial_view(self) -> None:
        if self.gl_widget is not None and not self._force_fallback:
            self.stack.setCurrentWidget(self.gl_widget)
        else:
            self.stack.setCurrentWidget(self.fallback_widget)
            if self._force_fallback and not self._gl_failed:
                self._fallback_reason = self._fallback_reason or "2D fallback selected."
        self._update_render_status()

    def _force_fallback_view(self) -> None:
        if self._active_view() is self.fallback_widget:
            if self.gl_widget is not None and not self._gl_failed:
                self.stack.setCurrentWidget(self.gl_widget)
                self.fallback_btn.setText("Use 2D fallback")
                self._copy_view_state(self.fallback_widget, self.gl_widget)
                self._update_render_status()
            return
        self._fallback_reason = "2D fallback selected manually. It uses the same volume and masks."
        self._copy_view_state(self._active_view(), self.fallback_widget)
        self.stack.setCurrentWidget(self.fallback_widget)
        self.fallback_btn.setText("Return to GPU view" if self.gl_widget is not None and not self._gl_failed else "2D fallback active")
        self._update_render_status()

    def _on_renderer_failed(self, message: str) -> None:
        self._gl_failed = True
        self._fallback_reason = message
        gl = self.gl_widget
        if gl is not None and self._active_view() is gl:
            self._copy_view_state(gl, self.fallback_widget)
            self.stack.setCurrentWidget(self.fallback_widget)
        self.fallback_btn.setText("2D fallback active")
        self.fallback_btn.setEnabled(False)
        self._update_render_status()
        self._try_emit_status(f"GPU renderer unavailable — using 2D fallback. {message}")

    def _current_volume(self):
        if not self._historical_mode and self.live_volume is not None:
            return self.live_volume.volume
        return self.state.frame_volume()

    def _copy_view_state(self, src, dst) -> None:
        if src is None or dst is None or src is dst:
            return
        vol = self._current_volume()
        dst.set_slice_fraction(self.state.slice_fraction)
        dst.set_cinematic(self.cinematic)
        if hasattr(dst, "set_threshold_dbz"):
            dst.set_threshold_dbz(self.threshold_dbz)
        if hasattr(dst, "set_slice_axis"):
            dst.set_slice_axis(self.slice_axis)
        if hasattr(dst, "set_elevation_km"):
            dst.set_elevation_km(self.elevation_km)
        if hasattr(dst, "set_mode_label"):
            dst.set_mode_label("HISTORICAL REPLAY" if self._historical_mode else "LIVE NEXRAD")
        if hasattr(dst, "set_show_lightning"):
            dst.set_show_lightning(self._show_lightning)
        if hasattr(dst, "set_show_cell_cones"):
            dst.set_show_cell_cones(self._show_cells)
        if hasattr(dst, "set_storm_cells"):
            dst.set_storm_cells(self._storm_cells)
        if hasattr(dst, "set_lightning_strikes"):
            dst.set_lightning_strikes(self._lightning_strikes)
        if hasattr(dst, "set_lightning_flashes"):
            dst.set_lightning_flashes(self._lightning_flashes)
        dst.set_volume(vol)
        if self._historical_mode:
            cur = self.state.cursor.current()
            sel = self.state.selection
            if sel and cur is not None and sel.get("frame_id") == cur.frame_id:
                dst.set_selected_point(sel.get("lat"), sel.get("lon"), sel.get("z_km"))
            else:
                dst.set_selected_point(None, None, None)
        elif self._live_selection is not None:
            dst.set_selected_point(*self._live_selection)
        else:
            dst.set_selected_point(None, None, None)

    def _apply_renderer_settings(self) -> None:
        label = "HISTORICAL REPLAY" if self._historical_mode else "LIVE NEXRAD"
        for w in (self.gl_widget, self.fallback_widget):
            if w is None:
                continue
            if hasattr(w, "set_threshold_dbz"):
                w.set_threshold_dbz(self.threshold_dbz)
            if hasattr(w, "set_slice_axis"):
                w.set_slice_axis(self.slice_axis)
            if hasattr(w, "set_elevation_km"):
                w.set_elevation_km(self.elevation_km)
            if hasattr(w, "set_mode_label"):
                w.set_mode_label(label)
            if hasattr(w, "set_show_lightning"):
                w.set_show_lightning(self._show_lightning)
            if hasattr(w, "set_show_cell_cones"):
                w.set_show_cell_cones(self._show_cells)

    def telemetry(self) -> dict:
        active = self._active_view()
        fn = getattr(active, "telemetry", None)
        if callable(fn):
            try:
                info = dict(fn())
                if self._flash_override_fps is not None:
                    info["fps"] = float(self._flash_override_fps)
                return info
            except Exception:
                pass
        info = dict(getattr(active, "gl_info", {}) or {})
        info.setdefault("renderer", info.get("adapter", "QPainter"))
        info.setdefault("fallback", active is self.fallback_widget)
        info.setdefault("is_gpu", bool(info.get("is_gpu")) and active is self.gl_widget)
        info.setdefault("fps", 0.0)
        return info

    def renderer_mode(self) -> str:
        """Return ``volumetric_gl`` or ``software_fallback`` for the active view."""
        active = self._active_view()
        info = self.telemetry()
        is_gpu = bool(info.get("is_gpu")) and active is self.gl_widget and not info.get("fallback", False)
        return "volumetric_gl" if is_gpu else "software_fallback"

    def renderer_text(self) -> str:
        """Short renderer readout for the workstation footer, e.g. ``VOLUMETRIC GL (60.4 FPS)``."""
        info = self.telemetry()
        fps = float(info.get("fps") or 0.0)
        if self.renderer_mode() == "volumetric_gl":
            base = "VOLUMETRIC GL"
        else:
            base = "SOFTWARE FALLBACK"
        return f"{base} ({fps:.1f} FPS)" if fps > 0.2 else base

    def _update_render_status(self) -> None:
        active = self._active_view()
        info = self.telemetry()
        is_gpu = bool(info.get("is_gpu")) and active is self.gl_widget and not info.get("fallback", False)
        fps = float(info.get("fps") or 0.0)
        if is_gpu:
            fps_txt = f" ({fps:.1f} FPS)" if fps > 0.2 else ""
            self.renderer_label.setText(f"RENDERER: VOLUMETRIC GL{fps_txt}")
            self.render_pill.set_state(f"GPU · OPENGL 3.3 · {fps:.0f} FPS" if fps > 0.2 else "GPU · OPENGL 3.3", "live")
        else:
            fps_txt = f" ({fps:.1f} FPS)" if fps > 0.2 else ""
            self.renderer_label.setText(f"RENDERER: SOFTWARE FALLBACK{fps_txt}")
            self.render_pill.set_state(f"2D FALLBACK · {fps:.0f} FPS" if fps > 0.2 else "2D FALLBACK", "amber")
        adapter = info.get("adapter") or info.get("renderer") or "QPainter"
        version = info.get("version") or ""
        name = (info.get("renderer") or adapter).replace("/PCIe/SSE2", "")
        if active is self.gl_widget:
            self.render_status.setText(f"Rendering: {name} · {version} · {fps:.0f} FPS" if fps > 0.2 else f"Rendering: {name} · {version}")
            self.render_status.setToolTip(
                f"Adapter: {adapter}\nVersion: {version}\nGPU: {'yes' if info.get('is_gpu') else 'no'}\n"
                f"FPS: {fps:.1f}\nPaint median: {info.get('paint_ms_median', 0):.2f} ms\n"
                f"Max 3D texture: {info.get('max_3d_texture_size', 0)}"
            )
        else:
            why = self._fallback_reason or "2D QPainter slice selected."
            self.render_status.setText(f"Rendering: 2D QPainter fallback. {why}")
            self.render_status.setToolTip(why)

    # ---- controls -----------------------------------------------------
    def set_cinematic(self, enabled: bool) -> None:
        self.cinematic = bool(enabled)
        role(self.data_btn, "seg")
        self.data_btn.setProperty("active", "false" if self.cinematic else "true")
        self.cine_btn.setProperty("role", "seg")
        self.cine_btn.setProperty("active", "true" if self.cinematic else "false")
        for b in (self.data_btn, self.cine_btn):
            b.style().unpolish(b)
            b.style().polish(b)
        if self.gl_widget is not None:
            self.gl_widget.set_cinematic(self.cinematic)
        self.fallback_widget.set_cinematic(self.cinematic)
        if self.cinematic:
            self.view_pill.set_state("CINEMATIC VIEW · CLOUDS ILLUSTRATIVE", "amber")
        else:
            self.view_pill.set_state("DATA VIEW", "muted")

    def _set_camera_button_active(self, active_key: str) -> None:
        for key, btn in self.camera_buttons.items():
            btn.setProperty("active", "true" if key == active_key else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _preset(self, name: str) -> None:
        key = str(name or "").lower()
        active_key = key
        if key in {"vertical_cross_section", "vertical"}:
            active_key = "vertical"
        self._set_camera_button_active(active_key)
        if self.gl_widget is not None:
            self.gl_widget.preset_view(active_key)
            cams = self.gl_widget.preset_target(active_key)
            self.pitch_slider.blockSignals(True)
            self.pitch_slider.setValue(int(round(cams.pitch_deg)))
            self.pitch_slider.blockSignals(False)
            self.pitch_label.setText(f"{int(round(cams.pitch_deg))}°")
        self.fallback_widget.preset_view(active_key)
        if active_key == "vertical":
            self.slice_axis_combo.setCurrentIndex(self.slice_axis_combo.findData("lat"))

    def _reset_view(self) -> None:
        if self.gl_widget is not None:
            self.gl_widget.reset_view()
        self._set_camera_button_active("perspective")
        self.pitch_slider.blockSignals(True)
        self.pitch_slider.setValue(24)
        self.pitch_slider.blockSignals(False)
        self.pitch_label.setText("24°")
        self.fallback_widget.preset_view("perspective")

    def _on_pitch(self, value: int) -> None:
        self.pitch_label.setText(f"{int(value)}°")
        if self.gl_widget is not None:
            self.gl_widget.set_camera(pitch_deg=float(value))

    def _on_slice_slider(self, value: int) -> None:
        self.state.set_slice_fraction(value / 1000.0)

    def _on_view_slice_changed(self, fraction: float) -> None:
        self.state.set_slice_fraction(fraction)

    def _on_axis_changed(self, _index: int) -> None:
        axis = str(self.slice_axis_combo.currentData() or "lat")
        self.slice_axis = "lon" if axis == "lon" else "lat"
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_slice_axis"):
                w.set_slice_axis(self.slice_axis)
        self.slice_axis_label.setText("Longitude" if self.slice_axis == "lon" else "Latitude")
        self._sync_slice()
        self._sync_selection()
        self._update_render_status()

    def _on_threshold(self, value: int) -> None:
        self.threshold_dbz = float(value)
        self.threshold_label.setText(f"{int(value)} dBZ")
        self.colorbar.set_threshold(float(value))
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_threshold_dbz"):
                w.set_threshold_dbz(self.threshold_dbz)
        self._update_render_status()

    def _on_elevation_lock(self, checked: bool) -> None:
        if checked:
            km = self.elevation_slider.value() / 10.0
            self.elevation_km = km
            self.elevation_label.setText(f"{km:.1f} km")
        else:
            self.elevation_km = None
            self.elevation_label.setText("off")
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_elevation_km"):
                w.set_elevation_km(self.elevation_km)
        self._update_render_status()

    def _on_elevation_slider(self, value: int) -> None:
        km = float(value) / 10.0
        if not self.elevation_lock_btn.isChecked():
            self.elevation_lock_btn.setChecked(True)  # triggers _on_elevation_lock
        else:
            self.elevation_km = km
            self.elevation_label.setText(f"{km:.1f} km")
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None and hasattr(w, "set_elevation_km"):
                    w.set_elevation_km(km)

    # ---- tactical overlay API ----------------------------------------
    def set_storm_cells(self, cells: list[StormCellTrack] | None, *, external: bool = True) -> None:
        """Inject tracked cells (also used by the Phase 2 orchestrator wiring)."""
        self._storm_cells = list(cells or [])
        self._external_cells = bool(cells) and bool(external)
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_storm_cells"):
                w.set_storm_cells(self._storm_cells)

    def storm_cells(self) -> list[StormCellTrack]:
        return list(self._storm_cells)

    def set_lightning_strikes(self, strikes: list[LightningStrike] | None) -> None:
        self._lightning_strikes = list(strikes or [])
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_lightning_strikes"):
                w.set_lightning_strikes(self._lightning_strikes)

    def apply_state_tactical(self, cells=None, strikes=None, flashes=None) -> None:
        """Apply state-level tracked cells, lightning strikes and flash pulses."""
        clean_cells = list(cells or [])
        if clean_cells:
            self.set_storm_cells(clean_cells)
        elif self._external_cells:
            self._external_cells = False
            self._retrack_current_frame()
        self.set_lightning_strikes(strikes)
        self.set_lightning_flashes(flashes)

    def set_lightning_flashes(self, flashes: list[tuple[float, float, float]] | None) -> None:
        clean: list[tuple[float, float, float]] = []
        for item in flashes or []:
            try:
                clean.append((float(item[0]), float(item[1]), float(item[2])))
            except (TypeError, ValueError, IndexError):
                continue
        self._lightning_flashes = clean[:8]
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_lightning_flashes"):
                w.set_lightning_flashes(self._lightning_flashes)

    def set_frame_rate(self, fps: float | None) -> None:
        """Optional injected frame-rate override for telemetry tests."""
        try:
            self._flash_override_fps = None if fps is None else float(fps)
        except (TypeError, ValueError):
            self._flash_override_fps = None
        self._update_render_status()

    def set_show_lightning(self, enabled: bool) -> None:
        self._show_lightning = bool(enabled)
        if self.lightning_chip.isChecked() != self._show_lightning:
            self.lightning_chip.blockSignals(True)
            self.lightning_chip.setChecked(self._show_lightning)
            self.lightning_chip.blockSignals(False)
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_show_lightning"):
                w.set_show_lightning(self._show_lightning)

    def set_show_cell_cones(self, enabled: bool) -> None:
        self._show_cells = bool(enabled)
        if self.cones_chip.isChecked() != self._show_cells:
            self.cones_chip.blockSignals(True)
            self.cones_chip.setChecked(self._show_cells)
            self.cones_chip.blockSignals(False)
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_show_cell_cones"):
                w.set_show_cell_cones(self._show_cells)

    def _location_for_tracker(self):
        place = getattr(self.state, "place", None)
        if place is None:
            return None
        lat = getattr(place, "lat", None)
        lon = getattr(place, "lon", None)
        if lat is None or lon is None:
            return None
        return (float(lat), float(lon))

    def _update_cells_for_volume(self, volume, scan_time=None) -> None:
        if self._external_cells:
            return
        if volume is None:
            self._storm_cells = []
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None and hasattr(w, "set_storm_cells"):
                    w.set_storm_cells([])
            return
        try:
            cells = self._tracker.update(volume, scan_time=scan_time, location=self._location_for_tracker())
        except Exception:
            cells = []
        self._storm_cells = cells
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and hasattr(w, "set_storm_cells"):
                w.set_storm_cells(cells)

    def _retrack_current_frame(self) -> None:
        vol = self._current_volume()
        cur = self.state.cursor.current() if self._historical_mode else None
        scan_time = getattr(cur, "time", None) if cur is not None else (
            self.live_volume.scan_time if self.live_volume is not None else None
        )
        self._update_cells_for_volume(vol, scan_time)

    # ---- transport ----------------------------------------------------
    def _state_timer(self):
        timer = getattr(self.state, "_play_timer", None)
        return timer

    def _on_play_clicked(self) -> None:
        if not self._historical_mode:
            # Playing the shared timeline moves into historical replay.
            self._historical_mode = True
            self._suppress_source_signal = True
            self.source_combo.setCurrentIndex(1)
            self._suppress_source_signal = False
            self._apply_source_mode()
        toggler = getattr(self.state, "toggle_play", None)
        if callable(toggler):
            toggler()

    def set_playback_speed(self, mult: float) -> None:
        try:
            speed = max(0.25, min(20.0, float(mult)))
        except (TypeError, ValueError):
            speed = 1.0
        self._playback_speed = speed
        timer = self._state_timer()
        base = getattr(self.state, "PLAY_INTERVAL_MS", 700) or 700
        try:
            self._play_interval_ms = int(base / speed)
            if timer is not None:
                timer.setInterval(max(20, self._play_interval_ms))
        except Exception:
            pass
        for m, btn in self.speed_buttons.items():
            btn.setProperty("active", "true" if abs(m - speed) < 0.01 else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _sync_play_state(self) -> None:
        playing = bool(getattr(self.state, "playing", False))
        self.play_btn.setText("Pause" if playing else "Play")
        if self.isVisible():
            self.setFocus(Qt.OtherFocusReason)

    def _sync_transport(self) -> None:
        cursor = getattr(self.state, "cursor", None)
        frames = list(getattr(cursor, "frames", []) or [])
        n = len(frames)
        self._suppress_transport = True
        self.timeline_slider.setRange(0, max(0, n - 1))
        idx = int(getattr(cursor, "index", 0) or 0)
        self.timeline_slider.setValue(max(0, min(max(0, n - 1), idx)))
        self._suppress_transport = False
        cur = cursor.current() if cursor is not None and hasattr(cursor, "current") else None
        if cur is not None:
            t_txt = cur.label or (format_utc(cur.time, "%H:%M UTC") if getattr(cur, "time", None) else "—")
            self.transport_time_label.setText(t_txt)
            if cur.missing:
                self.transport_time_label.setText(f"{t_txt} · GAP")
        else:
            self.transport_time_label.setText("—")
        last = frames[-1] if frames else None
        if last is not None:
            self.transport_end_label.setText(last.label or "")
        else:
            self.transport_end_label.setText("")
        self.timeline_slider.setEnabled(n > 1 and self._historical_mode)
        self.play_btn.setEnabled(n > 1)
        self._sync_play_state()

    def _on_transport_slider(self, value: int) -> None:
        if self._suppress_transport:
            return
        cursor = getattr(self.state, "cursor", None)
        frames = list(getattr(cursor, "frames", []) or [])
        if not frames or not (0 <= value < len(frames)):
            return
        if not self._historical_mode:
            self._historical_mode = True
            self._suppress_source_signal = True
            self.source_combo.setCurrentIndex(1)
            self._suppress_source_signal = False
            self._apply_source_mode()
        self.state.set_cursor_index(value)

    def _slice_bounds(self):
        vol = self._current_volume()
        if vol is not None:
            return vol.lat_min, vol.lat_max, vol.lon_min, vol.lon_max
        g = self.state.pack.grid
        return g["lat_min"], g["lat_max"], g["lon_min"], g["lon_max"]

    def _sync_slice(self) -> None:
        frac = self.state.slice_fraction
        lat0, lat1, lon0, lon1 = self._slice_bounds()
        if self.slice_axis == "lon":
            val = lon0 + frac * (lon1 - lon0)
            self.slice_label.setText(f"{abs(val):.3f}°W")
        else:
            val = lat0 + frac * (lat1 - lat0)
            self.slice_label.setText(f"{val:.3f}°N")
        self.slice_slider.blockSignals(True)
        self.slice_slider.setValue(int(round(frac * 1000)))
        self.slice_slider.blockSignals(False)
        if self.gl_widget is not None:
            self.gl_widget.set_slice_fraction(frac)
        self.fallback_widget.set_slice_fraction(frac)

    def _live_frame_ref(self) -> RadarFrameRef:
        scan = self.live_volume
        if scan is None:
            return RadarFrameRef(frame_id="live-none", time=None, label="live")
        return RadarFrameRef(
            frame_id=scan.frame_id,
            time=scan.scan_time,
            label=scan.scan_time.strftime("%H:%M:%S UTC") if scan.scan_time else "live",
            source_id=scan.source_key,
        )

    def _on_point_picked(self, lat: float, lon: float, z_km: float) -> None:
        if not self._historical_mode:
            if self.live_volume is None:
                return
            self._live_selection = (float(lat), float(lon), float(z_km))
            active = self._active_view()
            active.set_selected_point(lat, lon, z_km)
            sample = sample_volume(self.live_volume.volume, lat, lon, z_km)
            self.inspector.set_sample(sample, self._live_frame_ref())
            self._update_render_status()
            return
        cur = self.state.cursor.current()
        if cur is None or cur.missing:
            self.state.clear_selection()
            return
        self.state.set_selection(lat, lon, z_km)

    # ---- frame & selection sync --------------------------------------
    def _on_cursor_changed(self) -> None:
        if self._is_live_state() and not self._historical_mode:
            # Choosing a time on the shared timeline/citation enters historical replay.
            self._historical_mode = True
            self._suppress_source_signal = True
            self.source_combo.setCurrentIndex(1)
            self._suppress_source_signal = False
            self.live_banner.setVisible(False)
            self.live_info_label.setText("Historical replay selected · shared cursor controls the scans")
            self._apply_source_mode()
        self._sync_frame()

    def _sync_frame(self) -> None:
        if not self._historical_mode:
            if self.live_volume is not None:
                self._apply_live_volume(self.live_volume)
            else:
                for w in (self.gl_widget, self.fallback_widget):
                    if w is not None:
                        w.set_volume(None)
                        w.set_selected_point(None, None, None)
                if not self.live_error:
                    self.inspector.set_hint()
                self._update_render_status()
            self._refresh_header()
            self._sync_transport()
            return
        cur = self.state.cursor.current()
        active = self._active_view()
        if cur is None:
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
                    w.set_selected_point(None, None, None)
            self.inspector.set_hint()
            self._update_render_status()
            self._refresh_header()
            self._sync_transport()
            return
        if cur.missing:
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
                    w.set_selected_point(None, None, None)
            self.inspector.set_missing(cur)
            self.set_storm_cells([])
            self._external_cells = False
            self._update_render_status()
            self._refresh_header()
            self._sync_transport()
            return
        vol = self.state.frame_volume()
        if vol is None:
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
            self.inspector.set_missing(cur)
            self._sync_transport()
            return
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and w is not active:
                w.set_volume(vol)
        active.set_volume(vol)
        active.set_slice_fraction(self.state.slice_fraction)
        self._sync_selection()
        self._update_cells_for_volume(vol, cur.time)
        self._update_render_status()
        self._refresh_header()
        self._sync_transport()

    def _sync_selection(self) -> None:
        active = self._active_view()
        if not self._historical_mode:
            if self.live_volume is None or self._live_selection is None:
                active.set_selected_point(None, None, None)
                if self.live_volume is not None:
                    self.inspector.set_hint()
                return
            lat, lon, z = self._live_selection
            active.set_selected_point(lat, lon, z)
            sample = sample_volume(self.live_volume.volume, lat, lon, z)
            self.inspector.set_sample(sample, self._live_frame_ref())
            return
        cur = self.state.cursor.current()
        sel = self.state.selection
        if cur is None or cur.missing:
            active.set_selected_point(None, None, None)
            return
        if not sel or sel.get("frame_id") != cur.frame_id or sel.get("lat") is None:
            active.set_selected_point(None, None, None)
            self.inspector.set_hint()
            return
        vol = self.state.frame_volume()
        if vol is None:
            self.inspector.set_missing(cur)
            return
        sample = sample_volume(vol, sel["lat"], sel["lon"], sel["z_km"])
        sel["quality"] = sample.quality
        sel["dbz"] = sample.dbz
        active.set_selected_point(sel["lat"], sel["lon"], sel["z_km"])
        self.inspector.set_sample(sample, cur)

    # ---- keyboard / teardown -----------------------------------------
    def keyPressEvent(self, event) -> None:
        key = event.key()
        if self._historical_mode and key == Qt.Key_Left:
            self.state.step_cursor(-1, include_missing=True)
            event.accept()
            return
        if self._historical_mode and key == Qt.Key_Right:
            self.state.step_cursor(1, include_missing=True)
            event.accept()
            return
        if key == Qt.Key_Space:
            self.state.toggle_play()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self._closed = True
        self._live_loading = False
        self._live_loading_station = ""
        self._live_active_code = ""
        self._live_workers.clear()
        try:
            self._telemetry_timer.stop()
        except Exception:
            pass
        super().closeEvent(event)


__all__ = ["ColorbarWidget", "StormInspector", "StormLabWorkspace"]
