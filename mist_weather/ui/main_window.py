"""MIST main window: compact header, three workspaces, shared cursor and AI pane."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import APP_LONG_NAME, APP_NAME, __version__
from ..state import AppState
from ..util import utcnow
from .ai_pane import AIPane
from .radar_room import RadarRoomWorkspace
from .storm_lab import StormLabWorkspace
from .theme import AMBER, MUTED, role
from .today import TodayWorkspace
from .widgets import BrandMark, Pill, TimelineBar, logo_pixmap


class MainWindow(QMainWindow):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._ai_visible = True
        self._syncing_ai = False
        self.setWindowTitle(f"{APP_NAME} — {APP_LONG_NAME}")
        self.setWindowIcon(logo_pixmap(128))
        self.resize(1500, 950)
        self.setMinimumSize(1180, 760)
        self._build()
        self._wire()
        self._update_mode()
        self._update_workspace(self.state.workspace)
        self._update_provenance()
        self._update_timeline_controls()
        self._ai_visible = True
        self.ai_pane.setVisible(True)
        self.ai_btn.setChecked(True)
        # Start loading after the first paint so the window opens at once.
        QTimer.singleShot(60, self.state.start)

    # ---- construction -------------------------------------------------
    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("appRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- top bar ----
        self.top_bar = QWidget()
        self.top_bar.setObjectName("topBar")
        self.top_bar.setFixedHeight(64)
        tb = QHBoxLayout(self.top_bar)
        tb.setContentsMargins(18, 8, 14, 8)
        tb.setSpacing(12)
        tb.addWidget(BrandMark(38))
        brand_col = QVBoxLayout()
        brand_col.setSpacing(0)
        brand = QLabel(APP_NAME)
        brand.setObjectName("brand")
        brand_col.addWidget(brand)
        brand_sub = QLabel("METEOROLOGICAL INSIGHT AND SKY TRACKING")
        brand_sub.setObjectName("brandSub")
        brand_col.addWidget(brand_sub)
        tb.addLayout(brand_col)
        sep = QFrame()
        sep.setFixedWidth(1)
        sep.setStyleSheet("background: #1c2d40;")
        sep.setFixedHeight(32)
        tb.addSpacing(4)
        tb.addWidget(sep)
        tb.addSpacing(2)

        self.nav_buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("today", "Today", "Current conditions, forecast and official alerts (Ctrl+1)"),
            ("radar", "Radar Room", "2D reflectivity map and shared timeline (Ctrl+2)"),
            ("storm", "Storm Lab", "3D volume, vertical slice and data inspector (Ctrl+3)"),
        ):
            b = QPushButton(label)
            self.nav_buttons[key] = b
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(tip)
            b.setAccessibleName(label)
            b.clicked.connect(lambda _=False, k=key: self.state.set_workspace(k))
            tb.addWidget(b)
        tb.addStretch(1)

        self.mode_pill = Pill("LOADING", "muted")
        self.mode_pill.setToolTip("Data mode. Live, cached, sample and historical replay are never mixed silently.")
        tb.addWidget(self.mode_pill)
        self.offline_btn = QPushButton("Offline")
        self.offline_btn.setProperty("role", "toggle")
        self.offline_btn.setCheckable(True)
        self.offline_btn.setToolTip("Offline mode: cached weather only, storm replay always works (Ctrl+Shift+O)")
        self.offline_btn.toggled.connect(self._on_offline_toggled)
        tb.addWidget(self.offline_btn)
        self.ai_btn = QPushButton("AI Desk")
        self.ai_btn.setProperty("role", "toggle")
        self.ai_btn.setCheckable(True)
        self.ai_btn.setChecked(True)
        self.ai_btn.setToolTip("Show or hide the AI Weather Desk pane (Ctrl+Shift+A)")
        self.ai_btn.toggled.connect(self._set_ai_visible)
        tb.addWidget(self.ai_btn)
        self.present_btn = QPushButton("Present")
        self.present_btn.setProperty("role", "ghost")
        self.present_btn.setToolTip("Presentation view: hide controls, keep mode and provenance (F11)")
        self.present_btn.clicked.connect(lambda: self.state.set_presentation(not self.state.presentation))
        tb.addWidget(self.present_btn)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setProperty("role", "primary")
        refresh_btn.setToolTip("Refresh weather for the selected place (Ctrl+R / F5)")
        refresh_btn.clicked.connect(self.state.refresh)
        tb.addWidget(refresh_btn)
        outer.addWidget(self.top_bar)

        # ---- presentation bar (provenance + mode stay visible) ----
        self.presentation_bar = QWidget()
        self.presentation_bar.setObjectName("presentationBar")
        self.presentation_bar.setFixedHeight(36)
        pb = QHBoxLayout(self.presentation_bar)
        pb.setContentsMargins(18, 4, 12, 4)
        pb.setSpacing(8)
        mark = QLabel("●")
        mark.setStyleSheet(f"color: {AMBER}; font-size: 12px;")
        pb.addWidget(mark)
        self.presentation_label = QLabel("")
        self.presentation_label.setStyleSheet("font-size: 11px; font-weight: 600; color: #dbe7f2;")
        pb.addWidget(self.presentation_label, 1)
        exit_btn = QPushButton("Exit presentation (Esc)")
        exit_btn.setProperty("role", "ghost")
        exit_btn.setFixedHeight(26)
        exit_btn.clicked.connect(lambda: self.state.set_presentation(False))
        pb.addWidget(exit_btn)
        self.presentation_bar.setVisible(False)
        outer.addWidget(self.presentation_bar)

        # ---- workspace + AI pane ----
        self.content_row = QWidget()
        self.content_row.setObjectName("workspaceArea")
        cr = QHBoxLayout(self.content_row)
        cr.setContentsMargins(0, 0, 0, 0)
        cr.setSpacing(0)
        self.stack = QStackedWidget()
        self.today = TodayWorkspace(self.state)
        self.radar = RadarRoomWorkspace(self.state)
        self.storm = StormLabWorkspace(self.state)
        self.stack.addWidget(self.today)
        self.stack.addWidget(self.radar)
        self.stack.addWidget(self.storm)
        cr.addWidget(self.stack, 1)
        self.ai_pane = AIPane(self.state)
        cr.addWidget(self.ai_pane, 0)
        outer.addWidget(self.content_row, 1)

        # ---- shared timeline dock ----
        self.timeline_dock = QFrame()
        self.timeline_dock.setObjectName("timelineDock")
        td = QVBoxLayout(self.timeline_dock)
        td.setContentsMargins(18, 7, 18, 6)
        td.setSpacing(2)
        self.timeline_controls = QWidget()
        tc = QHBoxLayout(self.timeline_controls)
        tc.setContentsMargins(0, 0, 0, 0)
        tc.setSpacing(8)
        tl_title = QLabel("HISTORICAL REPLAY")
        tl_title.setStyleSheet(f"color: {AMBER}; font-size: 12px; font-weight: 750; letter-spacing: 1px;")
        tc.addWidget(tl_title)
        self.frame_title = QLabel("KTLX reflectivity · dBZ")
        self.frame_title.setStyleSheet("font-size: 11px; color: #b8c9da;")
        tc.addWidget(self.frame_title)
        tc.addStretch(1)
        self.prev_btn = QPushButton("Prev")
        self.prev_btn.setProperty("role", "ghost")
        self.prev_btn.setToolTip("Previous slot, including a missing slot (Left arrow)")
        self.prev_btn.clicked.connect(lambda: self.state.step_cursor(-1, include_missing=True))
        tc.addWidget(self.prev_btn)
        self.play_btn = QPushButton("Play")
        self.play_btn.setProperty("role", "primary")
        self.play_btn.setFixedWidth(76)
        self.play_btn.setToolTip("Play or pause the shared replay (Space). Reduced motion turns autoplay off.")
        self.play_btn.clicked.connect(self.state.toggle_play)
        tc.addWidget(self.play_btn)
        self.next_btn = QPushButton("Next")
        self.next_btn.setProperty("role", "ghost")
        self.next_btn.setToolTip("Next slot, including a missing slot (Right arrow)")
        self.next_btn.clicked.connect(lambda: self.state.step_cursor(1, include_missing=True))
        tc.addWidget(self.next_btn)
        self.latest_btn = QPushButton("Latest")
        self.latest_btn.setProperty("role", "ghost")
        self.latest_btn.setToolTip("Snap to the latest scan in the replay")
        self.latest_btn.clicked.connect(self._jump_latest)
        tc.addWidget(self.latest_btn)
        self.frame_stamp = Pill("", "muted")
        tc.addWidget(self.frame_stamp)
        td.addWidget(self.timeline_controls)
        self.timeline_bar = TimelineBar(self.state)
        td.addWidget(self.timeline_bar)
        outer.addWidget(self.timeline_dock)

        self.setStyleSheet("QStatusBar { background: #07111d; color: #8fa4ba; font-size: 10px; }")
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().setFixedHeight(20)
        self.statusBar().showMessage(f"{APP_NAME} {__version__} · Ready")

        self._build_shortcuts()

    def _build_shortcuts(self) -> None:
        def bind(seq: str, fn) -> None:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)

        bind("Ctrl+1", lambda: self.state.set_workspace("today"))
        bind("Ctrl+2", lambda: self.state.set_workspace("radar"))
        bind("Ctrl+3", lambda: self.state.set_workspace("storm"))
        bind("Ctrl+R", self.state.refresh)
        bind("F5", self.state.refresh)
        bind("F11", lambda: self.state.set_presentation(not self.state.presentation))
        bind("Esc", lambda: self.state.set_presentation(False))
        bind("Ctrl+Shift+A", lambda: self._set_ai_visible(not self._ai_visible))
        bind("Ctrl+Shift+O", lambda: self.offline_btn.toggle())

    # ---- wiring -------------------------------------------------------
    def _wire(self) -> None:
        s = self.state
        s.workspaceChanged.connect(self._update_workspace)
        s.presentationChanged.connect(self._apply_presentation)
        s.snapshotChanged.connect(self._update_mode)
        s.snapshotChanged.connect(self._update_provenance)
        s.weatherBusy.connect(lambda busy, _msg: self._on_weather_busy(busy))
        s.offlineChanged.connect(self._on_offline_changed)
        s.cursorChanged.connect(self._update_timeline_controls)
        s.cursorChanged.connect(self._update_provenance)
        s.playingChanged.connect(self._update_play_button)
        s.selectionChanged.connect(self._update_provenance)
        s.aiConfigChanged.connect(self._update_provenance)
        s.statusMessage.connect(self._show_status)
        self.timeline_bar.frameRequested.connect(self._timeline_clicked)
        self.ai_pane.collapseRequested.connect(lambda: self._set_ai_visible(False))
        self.offline_btn.blockSignals(True)
        self.offline_btn.setChecked(self.state.offline)
        self.offline_btn.blockSignals(False)

    def _show_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)

    def _on_weather_busy(self, busy: bool) -> None:
        # A new location starts a fresh desk conversation; old answers name the old place.
        if busy:
            self.ai_pane.clear_conversation()

    # ---- header / mode ------------------------------------------------
    def _update_mode(self) -> None:
        label = self.state.mode_label()
        if self.state.weather_loading and self.state.snapshot is None:
            label, tone = "LOADING", "muted"
        else:
            tone = {
                "LIVE": "live", "CACHED": "amber", "SAMPLE DATA": "amber",
                "ERROR": "red", "NO DATA": "muted", "LOADING": "muted",
            }.get(label, "muted")
        if self.state.offline and label not in {"LOADING", "SAMPLE DATA"}:
            label = f"{label} · OFFLINE"
        self.mode_pill.set_state(label, tone)
        self._update_provenance()

    def _on_offline_changed(self, offline: bool) -> None:
        self.offline_btn.blockSignals(True)
        self.offline_btn.setChecked(offline)
        self.offline_btn.setText("Offline: ON" if offline else "Offline")
        self.offline_btn.blockSignals(False)
        self._update_mode()

    def _on_offline_toggled(self, checked: bool) -> None:
        self.offline_btn.setText("Offline: ON" if checked else "Offline")
        self.state.set_offline(checked)

    def _update_provenance(self) -> None:
        line = self.state.provenance_line()
        self.presentation_label.setText("  ·  ".join(
            [APP_NAME, line.replace("MIST · ", "", 1), "Sources: NOAA NWS / NOAA NEXRAD"]
        ))

    # ---- workspaces ---------------------------------------------------
    def _update_workspace(self, name: str) -> None:
        idx = {"today": 0, "radar": 1, "storm": 2}.get(name, 0)
        self.stack.setCurrentIndex(idx)
        for key, btn in self.nav_buttons.items():
            btn.setProperty("role", "nav")
            btn.setProperty("active", "true" if key == name else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
            btn.update()
        if name == "storm":
            self.storm.setFocus(Qt.OtherFocusReason)
        elif name == "radar":
            self.radar.setFocus(Qt.OtherFocusReason)
        elif name == "today":
            self.today.setFocus(Qt.OtherFocusReason)

    def _set_ai_visible(self, visible: bool) -> None:
        self._ai_visible = bool(visible)
        if not self.state.presentation:
            self.ai_pane.setVisible(self._ai_visible)
        self.ai_btn.blockSignals(True)
        self.ai_btn.setChecked(self._ai_visible)
        self.ai_btn.blockSignals(False)

    def _apply_presentation(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self.top_bar.setVisible(not enabled)
        self.presentation_bar.setVisible(enabled)
        self.ai_pane.setVisible((not enabled) and self._ai_visible)
        self.timeline_controls.setVisible(not enabled)
        # Presentation keeps the instrument view, data inspector, timeline and
        # provenance, and hides control surfaces only.
        self.storm.controls.setVisible(not enabled)
        self._update_provenance()
        if enabled:
            self.storm.setFocus(Qt.OtherFocusReason)

    # ---- shared timeline dock ----------------------------------------
    def _timeline_clicked(self, index: int) -> None:
        self.state.set_cursor_index(index)

    def _jump_latest(self) -> None:
        present = self.state.cursor.present_indices()
        if present:
            self.state.set_cursor_index(present[-1])

    def _update_play_button(self, playing: bool) -> None:
        self.play_btn.setText("Pause" if playing else "Play")

    def _update_timeline_controls(self) -> None:
        cur = self.state.cursor.current()
        if cur is None:
            self.frame_title.setText("No frame")
            self.frame_stamp.set_state("—", "muted")
        elif cur.missing:
            self.frame_title.setText("Explicit missing slot — previous scan cleared; nothing is filled in")
            self.frame_stamp.set_state(f"{cur.label} · GAP", "red")
        else:
            self.frame_title.setText("KTLX super-resolution reflectivity · dBZ · same cursor in Radar Room and Storm Lab")
            self.frame_stamp.set_state(
                (cur.time.strftime("%Y-%m-%d %H:%M:%S UTC") if cur.time else cur.label), "muted"
            )
        self._update_play_button(self.state.playing)
        self._update_provenance()

    def closeEvent(self, event) -> None:
        self.state.set_playing(False)
        if self.state._desk is not None:
            self.state.cancel_ai()
        super().closeEvent(event)
