"""Storm Lab: live NEXRAD and historical replay volumes, slices, inspector and fallback."""
from __future__ import annotations

import os
import time
import uuid

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..contracts import (
    QUALITY_LABELS,
    AppMode,
    LiveVolumeScan,
    RadarFrameRef,
    RadarSite,
    TimelineCursor,
    VolumeSample,
)
from ..radar.pack import StormPack, sample_volume
from ..util import format_utc
from .theme import AMBER, MUTED, role, tone
from .widgets import Card, Pill, populate_location_combo, select_state_location

try:  # PySide6 is a hard dependency, but keep a clear error if OpenGL modules are absent.
    from ..render.gl_volume import VolumeRenderWidget
except Exception:  # pragma: no cover - only on a broken Qt install
    VolumeRenderWidget = None  # type: ignore

from ..render.fallback import FallbackSliceWidget


class StormInspector(QFrame):
    """Text route to the 3D sample: value, height, scan time, basis and source."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(18)

        left = QVBoxLayout()
        left.setSpacing(2)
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
        self.title_label.setStyleSheet("font-size: 13px; font-weight: 700;")
        left.addWidget(self.title_label)
        self.value_label = QLabel("— dBZ")
        self.value_label.setStyleSheet("font-size: 30px; font-weight: 750; color: #f3f7fb;")
        left.addWidget(self.value_label)
        self.meta_label = QLabel("")
        self.meta_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        self.meta_label.setWordWrap(True)
        left.addWidget(self.meta_label)
        left.addStretch(1)
        lay.addLayout(left, 0)

        right = QVBoxLayout()
        right.setSpacing(5)
        self.derivation_label = QLabel("")
        self.derivation_label.setWordWrap(True)
        self.derivation_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.derivation_label.setStyleSheet("color: #d7e3ef; font-size: 12px;")
        right.addWidget(self.derivation_label)
        self.source_label = QLabel("")
        self.source_label.setWordWrap(True)
        self.source_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.source_label.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        right.addWidget(self.source_label)
        right.addStretch(1)
        lay.addLayout(right, 1)

    def set_hint(self) -> None:
        self.quality_pill.set_state("NO SELECTION", "muted")
        self.title_label.setText("Select a point on the slice")
        self.value_label.setText("— dBZ")
        self.value_label.setStyleSheet("font-size: 30px; font-weight: 750; color: #f3f7fb;")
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
        self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #ffb3b3;")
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
            self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #a9bccf;")
        elif sample.quality == "measured_gate":
            self.quality_pill.set_state("MEASURED AT RADAR GATE", "live")
            self.title_label.setText("Reflectivity at a radar gate")
            self.value_label.setText(f"{sample.dbz:.1f} dBZ")
            self.value_label.setStyleSheet("font-size: 30px; font-weight: 750; color: #f3f7fb;")
        else:
            self.quality_pill.set_state("ESTIMATED BY GRIDDING", "amber")
            self.title_label.setText("Reflectivity from a gridded estimate")
            self.value_label.setText(f"{sample.dbz:.1f} dBZ")
            self.value_label.setStyleSheet("font-size: 30px; font-weight: 750; color: #ffe0a3;")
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
        self.threshold_dbz = 5.0
        self.slice_axis = "lat"
        self.elevation_km: float | None = None
        self._live_loader = self._default_live_loader

        self._build()
        self._wire_state()
        self._select_initial_view()
        self._apply_renderer_settings()
        self._init_sources()
        populate_location_combo(self.location_combo, self.state)
        self._sync_slice()
        self._sync_play_state()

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
        root.setContentsMargins(22, 16, 22, 14)
        root.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel("Storm Lab")
        title.setObjectName("pageTitle")
        titles.addWidget(title)
        sub = QLabel("Fly around a live or archived storm, slice through it, and understand what you are seeing.")
        sub.setObjectName("muted")
        titles.addWidget(sub)
        head.addLayout(titles, 1)
        loc_label = QLabel("LOCATION")
        loc_label.setObjectName("small")
        head.addWidget(loc_label)
        self.location_combo = QComboBox()
        self.location_combo.setObjectName("stormLocationSwitcher")
        self.location_combo.setMinimumWidth(190)
        self.location_combo.setAccessibleName("Choose location for Storm Lab")
        self.location_combo.setToolTip("Switch the active location. Today, Radar Room and Storm Lab stay in sync.")
        self.location_combo.currentIndexChanged.connect(self._on_location_combo_changed)
        head.addWidget(self.location_combo)
        self.mode_pill = Pill("HISTORICAL REPLAY", "amber")
        head.addWidget(self.mode_pill)
        self.view_pill = Pill("DATA VIEW", "muted")
        head.addWidget(self.view_pill)
        self.render_pill = Pill("GPU", "muted")
        head.addWidget(self.render_pill)
        root.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(12)

        controls = Card()
        cl = QVBoxLayout(controls)
        cl.setContentsMargins(14, 14, 14, 14)
        cl.setSpacing(8)

        def section(text: str) -> None:
            lbl = QLabel(text)
            lbl.setObjectName("sectionTitle")
            cl.addWidget(lbl)

        section("VIEW")
        row = QHBoxLayout()
        row.setSpacing(6)
        self.data_btn = QPushButton("Data View")
        self.data_btn.setProperty("role", "seg")
        self.data_btn.setProperty("active", "true")
        self.data_btn.setToolTip("Instrument colours and gridded estimates only. No illustrative clouds.")
        self.data_btn.clicked.connect(lambda: self.set_cinematic(False))
        row.addWidget(self.data_btn)
        self.cine_btn = QPushButton("Cinematic")
        self.cine_btn.setProperty("role", "seg")
        self.cine_btn.setToolTip("Adds atmospheric lighting and illustrative clouds. Clouds are labelled as not measured.")
        self.cine_btn.clicked.connect(lambda: self.set_cinematic(True))
        row.addWidget(self.cine_btn)
        cl.addLayout(row)
        self.view_note = QLabel("Data View: what the instrument captured and what was estimated.")
        self.view_note.setObjectName("small")
        self.view_note.setWordWrap(True)
        cl.addWidget(self.view_note)

        section("RADAR SOURCE")
        self.source_combo = QComboBox()
        self.source_combo.setToolTip("Choose the latest live NEXRAD volume or a historical storm replay.")
        self.source_combo.addItem("Live NEXRAD (latest scan)", "live")
        self.source_combo.addItem("Historical Storm Replays · KTLX 20 May 2013", "replay")
        cl.addWidget(self.source_combo)
        self.site_combo = QComboBox()
        self.site_combo.setToolTip("Nearest WSR-88D radar sites for the active location. Pick one to load its latest volume.")
        cl.addWidget(self.site_combo)
        self.live_info_label = QLabel("Live scan: waiting for radar site")
        self.live_info_label.setObjectName("small")
        self.live_info_label.setWordWrap(True)
        self.live_info_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        cl.addWidget(self.live_info_label)
        self.live_refresh_btn = QPushButton("Refresh live scan")
        self.live_refresh_btn.setProperty("role", "ghost")
        self.live_refresh_btn.setToolTip("Fetch the newest NEXRAD Level II volume from NOAA's public S3 mirror (background worker).")
        self.live_refresh_btn.clicked.connect(self.refresh_live)
        cl.addWidget(self.live_refresh_btn)

        section("CAMERA")
        cam_row1 = QHBoxLayout()
        cam_row1.setSpacing(6)
        for name in ("orbit", "overhead", "side"):
            b = QPushButton(name.capitalize())
            b.setProperty("role", "ghost")
            b.setToolTip({
                "orbit": "Orbit camera: left-drag to rotate, wheel to zoom.",
                "overhead": "Overhead view of the volume.",
                "side": "Low side view across the vertical slice.",
            }[name])
            b.clicked.connect(lambda _=False, n=name: self._preset(n))
            cam_row1.addWidget(b)
        cl.addLayout(cam_row1)
        self.reset_btn = QPushButton("Reset view")
        self.reset_btn.setProperty("role", "ghost")
        self.reset_btn.setToolTip("Reset the camera (double-click the view also resets it).")
        self.reset_btn.clicked.connect(self._reset_view)
        cl.addWidget(self.reset_btn)
        pitch_lbl_row = QHBoxLayout()
        p1 = QLabel("Camera altitude")
        p1.setObjectName("small")
        pitch_lbl_row.addWidget(p1)
        pitch_lbl_row.addStretch(1)
        self.pitch_label = QLabel("24°")
        self.pitch_label.setObjectName("small")
        pitch_lbl_row.addWidget(self.pitch_label)
        cl.addLayout(pitch_lbl_row)
        self.pitch_slider = QSlider(Qt.Horizontal)
        self.pitch_slider.setRange(4, 84)
        self.pitch_slider.setValue(24)
        self.pitch_slider.setToolTip("Raise or lower the camera angle above the storm.")
        self.pitch_slider.valueChanged.connect(self._on_pitch)
        cl.addWidget(self.pitch_slider)

        section("VERTICAL CROSS-SECTION")
        axis_row = QHBoxLayout()
        axis_row.setSpacing(6)
        axis_lbl = QLabel("Cut plane")
        axis_lbl.setObjectName("small")
        axis_row.addWidget(axis_lbl)
        self.slice_axis_combo = QComboBox()
        self.slice_axis_combo.addItem("Latitude cut (E–W)", "lat")
        self.slice_axis_combo.addItem("Longitude cut (N–S)", "lon")
        self.slice_axis_combo.setToolTip("Choose an east-west RHI-style plane at a latitude or a north-south plane at a longitude.")
        self.slice_axis_combo.currentIndexChanged.connect(self._on_axis_changed)
        axis_row.addWidget(self.slice_axis_combo, 1)
        cl.addLayout(axis_row)
        sl_row = QHBoxLayout()
        self.slice_axis_label = QLabel("Latitude")
        self.slice_axis_label.setObjectName("small")
        sl_row.addWidget(self.slice_axis_label)
        sl_row.addStretch(1)
        self.slice_label = QLabel("35.340°N")
        self.slice_label.setStyleSheet(f"color: {AMBER}; font-weight: 700; font-size: 12px;")
        sl_row.addWidget(self.slice_label)
        cl.addLayout(sl_row)
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setRange(0, 1000)
        self.slice_slider.setToolTip("Move the vertical cross-section cut plane through the storm.")
        self.slice_slider.valueChanged.connect(self._on_slice_slider)
        cl.addWidget(self.slice_slider)
        self.slice_note = QLabel("Drag the amber base line in the view, or use this slider. Click the lit slice to inspect.")
        self.slice_note.setObjectName("small")
        self.slice_note.setWordWrap(True)
        cl.addWidget(self.slice_note)

        section("THRESHOLD & ELEVATION")
        thr_row = QHBoxLayout()
        thr_lbl = QLabel("dBZ threshold")
        thr_lbl.setObjectName("small")
        thr_row.addWidget(thr_lbl)
        thr_row.addStretch(1)
        self.threshold_label = QLabel("5 dBZ")
        self.threshold_label.setStyleSheet(f"color: {AMBER}; font-weight: 700; font-size: 11px;")
        thr_row.addWidget(self.threshold_label)
        cl.addLayout(thr_row)
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(5, 45)
        self.threshold_slider.setValue(5)
        self.threshold_slider.setToolTip("Hide echoes weaker than this dBZ threshold in both GPU and 2D views.")
        self.threshold_slider.valueChanged.connect(self._on_threshold)
        cl.addWidget(self.threshold_slider)
        elev_row = QHBoxLayout()
        self.elevation_lock_btn = QPushButton("Lock elevation slice")
        self.elevation_lock_btn.setProperty("role", "ghost")
        self.elevation_lock_btn.setCheckable(True)
        self.elevation_lock_btn.setToolTip("Show a horizontal constant-altitude reference plane at the elevation below.")
        self.elevation_lock_btn.toggled.connect(self._on_elevation_lock)
        elev_row.addWidget(self.elevation_lock_btn, 1)
        self.elevation_label = QLabel("off")
        self.elevation_label.setObjectName("small")
        elev_row.addWidget(self.elevation_label)
        cl.addLayout(elev_row)
        self.elevation_slider = QSlider(Qt.Horizontal)
        self.elevation_slider.setRange(5, 180)
        self.elevation_slider.setValue(30)
        self.elevation_slider.setToolTip("Constant-altitude plane in km MSL. Moving it turns the elevation lock on.")
        self.elevation_slider.valueChanged.connect(self._on_elevation_slider)
        cl.addWidget(self.elevation_slider)

        self.fallback_btn = QPushButton("Use 2D fallback")
        self.fallback_btn.setProperty("role", "ghost")
        self.fallback_btn.setToolTip("Force the QPainter 2D slice fallback, the same path used when OpenGL 3.3 is unavailable.")
        self.fallback_btn.clicked.connect(self._force_fallback_view)
        cl.addWidget(self.fallback_btn)

        section("HISTORICAL PACK")
        pack = self.state.pack
        self.pack_label = QLabel(
            f"KTLX · 20 May 2013 · Moore, OK\n"
            f"{len([f for f in pack.frames if not f.missing])} scans + {len([f for f in pack.frames if f.missing])} explicit gap · {pack.pack_bytes / 1e6:.2f} MB\n"
            "Replays only; live NEXRAD is fetched separately. Reflectivity only."
        )
        self.pack_label.setObjectName("small")
        self.pack_label.setWordWrap(True)
        cl.addWidget(self.pack_label)
        self.render_status = QLabel("Rendering: starting OpenGL 3.3…")
        self.render_status.setObjectName("small")
        self.render_status.setWordWrap(True)
        cl.addWidget(self.render_status)
        cl.addStretch(1)

        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setFrameShape(QFrame.NoFrame)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        controls_scroll.setFixedWidth(268)
        controls_scroll.setWidget(controls)
        controls_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.controls_body = controls
        self.controls = controls_scroll
        body.addWidget(controls_scroll)

        right = QVBoxLayout()
        right.setSpacing(10)

        # Live status / error banner with wired recovery actions.
        self.live_banner = QFrame()
        self.live_banner.setObjectName("liveBanner")
        self.live_banner.setStyleSheet(
            "QFrame#liveBanner { background: #22181a; border: 1px solid #8a5057; border-radius: 10px; }"
        )
        bl = QVBoxLayout(self.live_banner)
        bl.setContentsMargins(12, 8, 12, 8)
        bl.setSpacing(6)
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

        self.inspector = StormInspector()
        right.addWidget(self.inspector)
        body.addLayout(right, 1)
        root.addLayout(body, 1)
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
        self._suppress_source_signal = True
        self.source_combo.setCurrentIndex(0 if live else 1)
        self._suppress_source_signal = False
        self._apply_source_mode()
        if live:
            # Show the waiting state until the background fetch answers.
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
        if not self._is_live_state():
            # Keep offline/replay content as-is; only the nearest-site list moves.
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
        self.live_volume = None
        self._live_selection = None
        if self._historical_mode:
            # Choosing a radar site is a live action: switch from replay only when LIVE is possible.
            if not self._is_live_state():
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
        self._update_render_status()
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

    def telemetry(self) -> dict:
        active = self._active_view()
        fn = getattr(active, "telemetry", None)
        if callable(fn):
            try:
                return dict(fn())
            except Exception:
                pass
        info = dict(getattr(active, "gl_info", {}) or {})
        info.setdefault("renderer", info.get("adapter", "QPainter"))
        info.setdefault("fallback", active is self.fallback_widget)
        info.setdefault("is_gpu", bool(info.get("is_gpu")) and active is self.gl_widget)
        info.setdefault("fps", 0.0)
        return info

    def _update_render_status(self) -> None:
        active = self._active_view()
        info = self.telemetry()
        is_gpu = bool(info.get("is_gpu")) and active is self.gl_widget
        fps = float(info.get("fps") or 0.0)
        if is_gpu:
            self.render_pill.set_state(f"GPU · OPENGL 3.3 · {fps:.0f} FPS" if fps > 0.2 else "GPU · OPENGL 3.3", "live")
        else:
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
            self.view_note.setText("Cinematic View adds atmospheric lighting and illustrative clouds. Clouds are NOT measured and do not show real cloud outlines.")
        else:
            self.view_pill.set_state("DATA VIEW", "muted")
            self.view_note.setText("Data View: what the instrument captured and what was estimated. No illustrative clouds.")

    def _preset(self, name: str) -> None:
        if self.gl_widget is not None:
            self.gl_widget.preset_view(name)
            cam = self.gl_widget.camera()
            self.pitch_slider.blockSignals(True)
            self.pitch_slider.setValue(int(round(cam.pitch_deg)))
            self.pitch_slider.blockSignals(False)
            self.pitch_label.setText(f"{int(round(cam.pitch_deg))}°")

    def _reset_view(self) -> None:
        if self.gl_widget is not None:
            self.gl_widget.reset_view()
        self.pitch_slider.blockSignals(True)
        self.pitch_slider.setValue(24)
        self.pitch_slider.blockSignals(False)
        self.pitch_label.setText("24°")
        self.fallback_widget.preset_view("orbit")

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

    def _sync_play_state(self) -> None:
        if self.isVisible():
            self.setFocus(Qt.OtherFocusReason)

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
            return
        if cur.missing:
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
                    w.set_selected_point(None, None, None)
            self.inspector.set_missing(cur)
            self._update_render_status()
            return
        vol = self.state.frame_volume()
        if vol is None:
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
            self.inspector.set_missing(cur)
            return
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and w is not active:
                w.set_volume(vol)
        active.set_volume(vol)
        active.set_slice_fraction(self.state.slice_fraction)
        self._sync_selection()
        self._update_render_status()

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
