"""MIST main window: daily-driver shell, workspaces, shared cursor and AI pane."""
from __future__ import annotations

import base64
import math
import os
import shutil
import subprocess
from datetime import datetime
from typing import Any

from PySide6.QtCore import QByteArray, QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QIcon,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from .. import APP_LONG_NAME, APP_NAME, __version__
from ..contracts import (
    AppMode,
    AIEndpointConfig,
    DEFAULT_AI_BASE_URLS,
    default_ai_base_url,
    normalize_ai_provider,
)
from ..state import AppState
from ..util import format_age, format_local, format_utc, parse_time, to_local, to_utc, utcnow
from .ai_pane import AIPane
from .radar_room import RadarRoomWorkspace
from .storm_lab import StormLabWorkspace
from .theme import (
    ACCENT,
    AMBER,
    BORDER_HAIRLINE,
    LIVE_GREEN,
    LIVE_RED,
    MUTED,
    SEVERE_AMBER,
    SPC_COLORS,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    role,
    tone,
)
from .today import TodayWorkspace
from .widgets import (
    BrandMark,
    Pill,
    TimelineBar,
    location_entries,
    logo_pixmap,
    populate_location_combo,
    select_state_location,
)

AI_PROVIDER_LABELS = [
    ("ollama", "Ollama"),
    ("lm_studio", "LM Studio"),
    ("llama_server", "llama-server"),
    ("vllm", "vLLM"),
    ("openai_compatible", "OpenAI-compatible"),
]


def _mode_value(mode: Any) -> str:
    return str(getattr(mode, "value", mode) or "").lower()


def _truthy_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _safe_save_config(cfg) -> None:
    if cfg is None or "PYTEST_CURRENT_TEST" in os.environ:
        return
    try:
        from ..config import save_config
        save_config(cfg)
    except Exception:
        pass


def _provider_label(provider: str) -> str:
    p = normalize_ai_provider(provider)
    for key, label in AI_PROVIDER_LABELS:
        if key == p:
            return label
    return p


# ---------------------------------------------------------------------------
# Settings dialog
# ---------------------------------------------------------------------------
class SettingsDialog(QDialog):
    """Full settings dialog: units, polling, AI endpoint, notifications and tray."""

    def __init__(self, config=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("MIST Settings")
        self.setMinimumWidth(520)
        self._config = config
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(12)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        body = QWidget()
        body.setObjectName("settingsBody")
        form = QVBoxLayout(body)
        form.setContentsMargins(0, 0, 8, 0)
        form.setSpacing(12)

        title = QLabel("Settings")
        title.setObjectName("pageTitle")
        form.addWidget(title)
        note = QLabel("Changes are stored in your local MIST config. No cloud account or API key is used.")
        note.setObjectName("small")
        note.setWordWrap(True)
        form.addWidget(note)

        # Units
        units = QFrame()
        units.setObjectName("card")
        ul = QFormLayout(units)
        ul.setContentsMargins(14, 12, 14, 12)
        ul.setHorizontalSpacing(12)
        ul.setVerticalSpacing(8)
        self.temperature_combo = QComboBox()
        self.temperature_combo.addItem("Fahrenheit (°F)", "F")
        self.temperature_combo.addItem("Celsius (°C)", "C")
        self.wind_combo = QComboBox()
        for label, val in (("mph", "mph"), ("km/h", "kmh"), ("m/s", "ms")):
            self.wind_combo.addItem(label, val)
        self.pressure_combo = QComboBox()
        self.pressure_combo.addItem("inHg", "inHg")
        self.pressure_combo.addItem("hPa", "hPa")
        self.distance_combo = QComboBox()
        self.distance_combo.addItem("miles", "mi")
        self.distance_combo.addItem("kilometres", "km")
        self.precip_combo = QComboBox()
        self.precip_combo.addItem("inches", "in")
        self.precip_combo.addItem("millimetres", "mm")
        ul.addRow("Temperature", self.temperature_combo)
        ul.addRow("Wind speed", self.wind_combo)
        ul.addRow("Pressure", self.pressure_combo)
        ul.addRow("Distance", self.distance_combo)
        ul.addRow("Precipitation", self.precip_combo)
        self.theme_combo = QComboBox()
        try:
            from .theme import THEME_NAMES
            for key, label in THEME_NAMES.items():
                self.theme_combo.addItem(label, key)
        except Exception:
            self.theme_combo.addItem("Obsidian Teal (default)", "obsidian")
        ul.addRow("Appearance theme", self.theme_combo)
        self.auto_locate_check = QCheckBox("Detect my current location at launch (keyless IP lookup)")
        ul.addRow(self.auto_locate_check)
        form.addWidget(units)

        # Polling
        poll = QFrame()
        poll.setObjectName("card")
        pl = QFormLayout(poll)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setHorizontalSpacing(12)
        pl.setVerticalSpacing(8)
        self.poll_alerts_spin = QSpinBox()
        self.poll_radar_spin = QSpinBox()
        self.poll_forecast_spin = QSpinBox()
        for spin, lo, hi, default in (
            (self.poll_alerts_spin, 30, 3600, 120),
            (self.poll_radar_spin, 60, 3600, 300),
            (self.poll_forecast_spin, 60, 3600, 600),
        ):
            spin.setRange(lo, hi)
            spin.setSingleStep(30)
            spin.setSuffix(" s")
            spin.setValue(int(default))
        pl.addRow("Alerts polling interval", self.poll_alerts_spin)
        pl.addRow("Radar polling interval", self.poll_radar_spin)
        pl.addRow("Forecast / current polling", self.poll_forecast_spin)
        form.addWidget(poll)

        # AI
        ai = QFrame()
        ai.setObjectName("card")
        al = QFormLayout(ai)
        al.setContentsMargins(14, 12, 14, 12)
        al.setHorizontalSpacing(12)
        al.setVerticalSpacing(8)
        self.ai_enabled_check = QCheckBox("Use a local or LAN model for explanation")
        self.ai_provider_combo = QComboBox()
        for key, label in AI_PROVIDER_LABELS:
            self.ai_provider_combo.addItem(label, key)
        self.ai_base_url_edit = QLineEdit()
        self.ai_base_url_edit.setPlaceholderText("Default: http://127.0.0.1:11434 or http://127.0.0.1:1234/v1")
        self.ai_model_edit = QLineEdit()
        self.ai_model_edit.setPlaceholderText("Model name loaded on your server")
        self.ai_timeout_spin = QDoubleSpinBox()
        self.ai_timeout_spin.setRange(5.0, 300.0)
        self.ai_timeout_spin.setDecimals(0)
        self.ai_timeout_spin.setSuffix(" s")
        self.ai_timeout_spin.setValue(30.0)
        al.addRow(self.ai_enabled_check)
        al.addRow("Provider", self.ai_provider_combo)
        al.addRow("Base URL", self.ai_base_url_edit)
        al.addRow("Model", self.ai_model_edit)
        al.addRow("Timeout", self.ai_timeout_spin)
        ai_note = QLabel(
            "Allowed hosts: localhost, private LAN IPs (10.x, 172.16–31.x, 192.168.x), "
            "Tailscale (100.64–127.x or *.ts.net) and *.local. Public cloud endpoints are rejected. "
            "MIST calculates all weather values in code; the model only explains validated facts."
        )
        ai_note.setObjectName("small")
        ai_note.setWordWrap(True)
        al.addRow(ai_note)
        form.addWidget(ai)

        # Tray + notifications
        tray_box = QFrame()
        tray_box.setObjectName("card")
        tl = QFormLayout(tray_box)
        tl.setContentsMargins(14, 12, 14, 12)
        tl.setVerticalSpacing(7)
        self.notify_warning_check = QCheckBox("Notify for new or upgraded Warnings")
        self.notify_watch_check = QCheckBox("Notify for new or upgraded Watches")
        self.notify_advisories_check = QCheckBox("Notify for new Advisories (off by default)")
        self.notify_forecast_check = QCheckBox("Notify for forecast changes (rain, wind, temperature, storms)")
        self.notify_forecast_check.setToolTip("Forecast notices come from the forecast, not from an official warning.")
        self.notify_forecast_rain_check = QCheckBox("  Forecast: rain starting later")
        self.notify_forecast_wind_check = QCheckBox("  Forecast: stronger wind or gusts")
        self.notify_forecast_temp_check = QCheckBox("  Forecast: sharp temperature drop or freeze")
        self.notify_forecast_storm_check = QCheckBox("  Forecast: thunderstorm mention or risk")
        self._forecast_kind_checks = (
            self.notify_forecast_rain_check, self.notify_forecast_wind_check,
            self.notify_forecast_temp_check, self.notify_forecast_storm_check,
        )
        for check in self._forecast_kind_checks:
            check.setEnabled(True)
        self.notify_forecast_check.toggled.connect(self._sync_forecast_checks)
        self.notify_radius_spin = QDoubleSpinBox()
        self.notify_radius_spin.setRange(0.0, 250.0)
        self.notify_radius_spin.setDecimals(0)
        self.notify_radius_spin.setSingleStep(5.0)
        self.notify_radius_spin.setSuffix(" mi")
        self.notify_radius_spin.setSpecialValueText("Any distance")
        self.notify_radius_spin.setValue(25.0)
        self.notify_radius_spin.setToolTip("Only notify when alert geometry is within this distance of the active location. 0 = any distance.")
        self.tray_enabled_check = QCheckBox("Show system tray icon when a tray is available")
        self.minimize_to_tray_check = QCheckBox("Minimize to tray instead of taskbar")
        self.close_to_tray_check = QCheckBox("Close button hides MIST to tray")
        self.notify_warning_check.setChecked(True)
        self.notify_watch_check.setChecked(True)
        self.tray_enabled_check.setChecked(True)
        tl.addRow("Alert radius", self.notify_radius_spin)
        for w in (self.notify_warning_check, self.notify_watch_check, self.notify_advisories_check,
                  self.notify_forecast_check, self.notify_forecast_rain_check,
                  self.notify_forecast_wind_check, self.notify_forecast_temp_check,
                  self.notify_forecast_storm_check,
                  self.tray_enabled_check, self.minimize_to_tray_check, self.close_to_tray_check):
            tl.addRow(w)
        forecast_note = QLabel("Forecast notices are forecasts, not official warnings.")
        forecast_note.setObjectName("small")
        forecast_note.setWordWrap(True)
        tl.addRow(forecast_note)
        form.addWidget(tray_box)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setProperty("role", "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.load_from_config(config)
        # Fit shorter laptop screens (1280x720): the form scrolls inside the dialog.
        try:
            from PySide6.QtGui import QGuiApplication
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                avail = screen.availableGeometry()
                h = max(420, min(880, int(avail.height()) - 60))
                parent = self.parentWidget()
                if parent is not None and parent.height() > 0:
                    h = max(420, min(h, int(parent.height()) - 20))
                w = max(520, min(580, int(avail.width()) - 80))
                self.setMaximumHeight(h)
                self.resize(w, h)
        except Exception:
            pass

    def _sync_forecast_checks(self, enabled: bool) -> None:
        for check in getattr(self, "_forecast_kind_checks", ()):
            check.setEnabled(bool(enabled))

    def load_from_config(self, config) -> None:
        c = config
        def attr(name, default):
            return getattr(c, name, default) if c is not None else default
        self._set_combo_data(self.temperature_combo, attr("temperature_unit", "F"))
        self._set_combo_data(self.wind_combo, attr("wind_unit", "mph"))
        self._set_combo_data(self.pressure_combo, attr("pressure_unit", "inHg"))
        self._set_combo_data(self.distance_combo, attr("distance_unit", "mi"))
        self._set_combo_data(self.precip_combo, attr("precip_unit", "in"))
        self.poll_alerts_spin.setValue(int(attr("poll_alerts_seconds", 120)))
        self.poll_radar_spin.setValue(int(attr("poll_radar_seconds", 300)))
        self.poll_forecast_spin.setValue(int(attr("poll_forecast_seconds", 600)))
        self.ai_enabled_check.setChecked(bool(attr("ai_enabled", False)))
        provider = normalize_ai_provider(attr("ai_provider", "ollama"))
        self._set_combo_data(self.ai_provider_combo, provider)
        self.ai_base_url_edit.setText(str(attr("ai_base_url", "") or ""))
        self.ai_model_edit.setText(str(attr("ai_model", "") or ""))
        self.ai_timeout_spin.setValue(float(attr("ai_timeout", 30.0) or 30.0))
        self.notify_warning_check.setChecked(bool(attr("notify_warning", True)))
        self.notify_watch_check.setChecked(bool(attr("notify_watch", True)))
        self.notify_advisories_check.setChecked(bool(attr("notify_advisories", False)))
        self.notify_forecast_check.setChecked(bool(attr("notify_forecast", True)))
        self.notify_forecast_rain_check.setChecked(bool(attr("notify_forecast_rain", True)))
        self.notify_forecast_wind_check.setChecked(bool(attr("notify_forecast_wind", True)))
        self.notify_forecast_temp_check.setChecked(bool(attr("notify_forecast_temp", True)))
        self.notify_forecast_storm_check.setChecked(bool(attr("notify_forecast_storm", True)))
        self._sync_forecast_checks(self.notify_forecast_check.isChecked())
        self.notify_radius_spin.setValue(float(attr("notify_radius_miles", 25.0) or 0.0))
        self._set_combo_data(self.theme_combo, str(attr("theme", "obsidian") or "obsidian"))
        self.auto_locate_check.setChecked(bool(attr("auto_locate", True)))
        self.tray_enabled_check.setChecked(bool(attr("tray_enabled", True)))
        self.minimize_to_tray_check.setChecked(bool(attr("minimize_to_tray", False)))
        self.close_to_tray_check.setChecked(bool(attr("close_to_tray", False)))

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx < 0:
            idx = combo.findText(str(value))
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def values(self) -> dict:
        return {
            "temperature_unit": self.temperature_combo.currentData(),
            "wind_unit": self.wind_combo.currentData(),
            "pressure_unit": self.pressure_combo.currentData(),
            "distance_unit": self.distance_combo.currentData(),
            "precip_unit": self.precip_combo.currentData(),
            "poll_alerts_seconds": int(self.poll_alerts_spin.value()),
            "poll_radar_seconds": int(self.poll_radar_spin.value()),
            "poll_forecast_seconds": int(self.poll_forecast_spin.value()),
            "ai_enabled": bool(self.ai_enabled_check.isChecked()),
            "ai_provider": normalize_ai_provider(self.ai_provider_combo.currentData()),
            "ai_base_url": self.ai_base_url_edit.text().strip(),
            "ai_model": self.ai_model_edit.text().strip(),
            "ai_timeout": float(self.ai_timeout_spin.value()),
            "notify_warning": bool(self.notify_warning_check.isChecked()),
            "notify_watch": bool(self.notify_watch_check.isChecked()),
            "notify_advisories": bool(self.notify_advisories_check.isChecked()),
            "notify_forecast": bool(self.notify_forecast_check.isChecked()),
            "notify_forecast_rain": bool(self.notify_forecast_rain_check.isChecked()),
            "notify_forecast_wind": bool(self.notify_forecast_wind_check.isChecked()),
            "notify_forecast_temp": bool(self.notify_forecast_temp_check.isChecked()),
            "notify_forecast_storm": bool(self.notify_forecast_storm_check.isChecked()),
            "notify_radius_miles": float(self.notify_radius_spin.value()),
            "theme": str(self.theme_combo.currentData() or "obsidian"),
            "auto_locate": bool(self.auto_locate_check.isChecked()),
            "tray_enabled": bool(self.tray_enabled_check.isChecked()),
            "minimize_to_tray": bool(self.minimize_to_tray_check.isChecked()),
            "close_to_tray": bool(self.close_to_tray_check.isChecked()),
        }


# ---------------------------------------------------------------------------
# Location search / manage dialog
# ---------------------------------------------------------------------------
class _GeocodeSignals(QObject):
    done = Signal(object, str)


class _GeocodeJob(QRunnable):
    def __init__(self, query: str, cache=None):
        super().__init__()
        self.query = query
        self.cache = cache
        self.signals = _GeocodeSignals()

    def run(self):
        try:
            from ..providers import places as places_mod
            fn = getattr(places_mod, "search_places", None)
            results = fn(self.query, cache=self.cache) if callable(fn) else []
            if not results:
                single = getattr(places_mod, "geocode_place", None)
                if callable(single):
                    results = [single(self.query, cache=self.cache)]
            self.signals.done.emit(list(results or []), "")
        except Exception as exc:  # noqa: BLE001
            self.signals.done.emit([], str(exc))


class LocationDialog(QDialog):
    """Search keyless geocoding, add a location, and manage saved locations."""

    searchFinished = Signal(int, object, str)

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.setWindowTitle("Saved Locations")
        self.setMinimumWidth(560)
        self.setMinimumHeight(520)
        self._search_results: list = []
        self._geocode_jobs: set = set()
        self._search_seq = 0
        self.searchFinished.connect(self._on_search_finished)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)

        title = QLabel("Locations")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        note = QLabel(
            "Live search supports US ZIP codes, \"City, ST\", and \"lat, lon\". "
            "Uses keyless Open-Meteo geocoding with a Nominatim fallback. Locations stay local."
        )
        note.setObjectName("small")
        note.setWordWrap(True)
        root.addWidget(note)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("locationSearchEdit")
        self.search_edit.setPlaceholderText("ZIP code, City, ST, or lat, lon — e.g. 30132 or Dallas, TX")
        self.search_edit.returnPressed.connect(self.start_search)
        search_row.addWidget(self.search_edit, 1)
        self.search_btn = QPushButton("Search")
        self.search_btn.setObjectName("locationSearchButton")
        self.search_btn.setProperty("role", "primary")
        self.search_btn.clicked.connect(self.start_search)
        search_row.addWidget(self.search_btn)
        root.addLayout(search_row)

        self.status_label = QLabel("Enter a ZIP code, city, or coordinates to search.")
        self.status_label.setObjectName("locationStatus")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        root.addWidget(self.status_label)

        results_label = QLabel("SEARCH RESULTS")
        results_label.setObjectName("sectionTitle")
        root.addWidget(results_label)
        self.results_list = QListWidget()
        self.results_list.setObjectName("locationResults")
        self.results_list.setMaximumHeight(130)
        self.results_list.itemSelectionChanged.connect(self._update_buttons)
        self.results_list.itemDoubleClicked.connect(lambda _i: self._add_selected())
        root.addWidget(self.results_list)

        add_row = QHBoxLayout()
        self.add_btn = QPushButton("Add & switch")
        self.add_btn.setObjectName("locationAddButton")
        self.add_btn.setProperty("role", "primary")
        self.add_btn.setEnabled(False)
        self.add_btn.clicked.connect(self._add_selected)
        add_row.addWidget(self.add_btn)
        add_row.addStretch(1)
        root.addLayout(add_row)

        saved_label = QLabel("SAVED LOCATIONS")
        saved_label.setObjectName("sectionTitle")
        root.addWidget(saved_label)
        self.saved_list = QListWidget()
        self.saved_list.setObjectName("savedLocationsList")
        self.saved_list.itemSelectionChanged.connect(self._update_buttons)
        root.addWidget(self.saved_list, 1)

        manage = QHBoxLayout()
        manage.setSpacing(6)
        self.home_btn = QPushButton("Set home")
        self.home_btn.setObjectName("locationHomeButton")
        self.home_btn.clicked.connect(self._set_home_selected)
        self.pin_btn = QPushButton("Pin / unpin")
        self.pin_btn.setObjectName("locationPinButton")
        self.pin_btn.clicked.connect(self._pin_selected)
        self.up_btn = QPushButton("Move up")
        self.up_btn.setObjectName("locationUpButton")
        self.up_btn.clicked.connect(lambda: self._move_selected(-1))
        self.down_btn = QPushButton("Move down")
        self.down_btn.setObjectName("locationDownButton")
        self.down_btn.clicked.connect(lambda: self._move_selected(1))
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("locationDeleteButton")
        self.delete_btn.setProperty("role", "danger")
        self.delete_btn.clicked.connect(self._delete_selected)
        for b in (self.home_btn, self.pin_btn, self.up_btn, self.down_btn, self.delete_btn):
            b.setProperty("role", "ghost")
            manage.addWidget(b)
        self.delete_btn.setProperty("role", "danger")
        manage.addStretch(1)
        root.addLayout(manage)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.setObjectName("locationCloseButton")
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)

        self._populate_saved()
        self._update_buttons()

    # ---- helpers ----
    @staticmethod
    def _label_of(loc) -> str:
        return getattr(loc, "label", None) or getattr(loc, "name", "") or getattr(loc, "id", "Location")

    def _saved_locations(self) -> list:
        saved = getattr(self.state, "saved_locations", None)
        if saved is not None:
            return list(saved)
        cfg = getattr(self.state, "config", None)
        raw = getattr(cfg, "saved_locations", None) if cfg is not None else None
        if raw:
            return list(raw)
        # Base/demo state in isolated tests: show real places only, never as fixtures.
        return [p for p in getattr(self.state, "places", []) or [] if not getattr(p, "sample", False)]

    def _populate_saved(self) -> None:
        selected = self._selected_saved()
        selected_id = getattr(selected, "id", "") if selected is not None else ""
        self.saved_list.blockSignals(True)
        self.saved_list.clear()
        current_id = getattr(getattr(self.state, "place", None), "id", "")
        cfg = getattr(self.state, "config", None)
        home_id = getattr(cfg, "home_location_id", "") if cfg is not None else ""
        self._saved_rows = self._saved_locations()
        for loc in self._saved_rows:
            lid = getattr(loc, "id", "")
            marks = []
            if getattr(loc, "is_home", False) or lid == home_id:
                marks.append("HOME")
            if lid == current_id:
                marks.append("ACTIVE")
            if getattr(loc, "pinned", False) is False:
                marks.append("unpinned")
            suffix = f"  [{', '.join(marks)}]" if marks else ""
            self.saved_list.addItem(f"{self._label_of(loc)}{suffix}")
            if selected_id and lid == selected_id:
                self.saved_list.setCurrentRow(self.saved_list.count() - 1)
        self.saved_list.blockSignals(False)

    def _selected_saved(self):
        row = self.saved_list.currentRow()
        if 0 <= row < len(getattr(self, "_saved_rows", [])):
            return self._saved_rows[row]
        return None

    def _update_buttons(self) -> None:
        has_result = self.results_list.currentRow() >= 0 and bool(self._search_results)
        has_saved = self._selected_saved() is not None
        self.add_btn.setEnabled(has_result)
        for b in (self.home_btn, self.pin_btn, self.up_btn, self.down_btn, self.delete_btn):
            b.setEnabled(has_saved)

    def _on_search_finished(self, seq: int, results, error: str = "") -> None:
        if seq != self._search_seq:
            return
        self._set_search_results(results, error)

    def _emit_search_finished(self, seq: int, results, error: str = "") -> None:
        try:
            self.searchFinished.emit(seq, results, str(error or ""))
        except RuntimeError:
            pass

    def _set_search_results(self, results, error: str = "") -> None:
        try:
            self.search_btn.setEnabled(True)
        except RuntimeError:
            return
        try:
            self._search_results = list(results or [])
            self.results_list.clear()
            for loc in self._search_results:
                self.results_list.addItem(self._label_of(loc))
            if self._search_results:
                self.results_list.blockSignals(True)
                self.results_list.setCurrentRow(0)
                self.results_list.blockSignals(False)
            if error:
                self.status_label.setText(f"Search failed: {error}")
            elif self._search_results:
                self.status_label.setText(
                    f"{len(self._search_results)} place(s) found. Select one and choose Add & switch."
                )
            else:
                self.status_label.setText("No places found. Try a ZIP code, \"City, ST\", or lat, lon.")
        except RuntimeError:
            return
        self._update_buttons()

    def start_search(self) -> None:
        query = self.search_edit.text().strip()
        if not query:
            self.status_label.setText("Type a ZIP code, city, or coordinates first.")
            return
        self._search_seq += 1
        seq = self._search_seq
        self.search_btn.setEnabled(False)
        self.status_label.setText(f"Searching for “{query}”…")
        self.results_list.clear()
        self._search_results = []
        self._update_buttons()
        search_fn = getattr(self.state, "search_places", None)
        if callable(search_fn):
            def callback(results, error=""):
                # state.search_places may call this from a worker signal; route
                # through a dialog signal so widgets only change on the GUI thread.
                self._emit_search_finished(seq, results, error)
            try:
                search_fn(query, callback)
                return
            except TypeError:
                try:
                    res = search_fn(query)
                    if isinstance(res, list):
                        self._emit_search_finished(seq, res, "")
                        return
                except Exception as exc:  # noqa: BLE001
                    self._emit_search_finished(seq, [], str(exc))
                    return
            except Exception as exc:  # noqa: BLE001
                self._emit_search_finished(seq, [], str(exc))
                return
        # Fallback: run the provider geocoder off the UI thread when it exists.
        job = _GeocodeJob(query, cache=getattr(self.state, "cache", None))
        self._geocode_jobs.add(job)
        def finish(results, error):
            self._geocode_jobs.discard(job)
            self._emit_search_finished(seq, results, error)
        job.signals.done.connect(finish)
        QThreadPool.globalInstance().start(job)
        # If the provider build has no live geocoder, report it instead of hanging forever.
        QTimer.singleShot(100, lambda s=seq: self._check_search_support(s))

    def _check_search_support(self, seq: int | None = None) -> None:
        if seq is not None and seq != self._search_seq:
            return
        if not self.search_btn.isEnabled():
            try:
                from ..providers import places as places_mod
                if not hasattr(places_mod, "search_places") and not hasattr(places_mod, "geocode_place"):
                    self._emit_search_finished(seq if seq is not None else self._search_seq,
                                               [], "Live location search is not available in this build.")
            except Exception as exc:  # noqa: BLE001
                self._emit_search_finished(seq if seq is not None else self._search_seq, [], str(exc))

    def closeEvent(self, event) -> None:
        # Invalidate any late geocoder callback after the dialog closes.
        self._search_seq += 1
        super().closeEvent(event)

    # ---- add / manage ----
    def _add_selected(self) -> None:
        row = self.results_list.currentRow()
        if not (0 <= row < len(self._search_results)):
            return
        loc = self._search_results[row]
        add_fn = getattr(self.state, "add_saved_location", None)
        added = loc
        try:
            if callable(add_fn):
                result = add_fn(loc)
                if result is not None:
                    added = result
            else:
                cfg = getattr(self.state, "config", None)
                if cfg is not None:
                    cfg.saved_locations = list(getattr(cfg, "saved_locations", []) or []) + [loc]
                    _safe_save_config(cfg)
                cfg_sig = getattr(self.state, "configChanged", None)
                if cfg_sig is not None and hasattr(cfg_sig, "emit"):
                    cfg_sig.emit()
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Could not save location: {exc}")
            return
        lid = getattr(added, "id", None) or getattr(loc, "id", "")
        switched = False
        switch_fn = getattr(self.state, "switch_location", None)
        if callable(switch_fn) and lid:
            try:
                switch_fn(lid)
                switched = True
            except Exception:
                switched = False
        if not switched:
            load_fn = getattr(self.state, "load_place", None)
            to_place = getattr(added, "to_place", None)
            if callable(load_fn):
                try:
                    load_fn(to_place() if callable(to_place) else added)
                except Exception:
                    pass
        self.status_label.setText(f"Added and switched to {self._label_of(added)}.")
        self._populate_saved()
        self._update_buttons()

    def _persist_manage(self) -> None:
        cfg = getattr(self.state, "config", None)
        if cfg is not None:
            try:
                saved = getattr(self.state, "saved_locations", None)
                if saved is not None:
                    cfg.saved_locations = list(saved)
            except Exception:
                pass
            _safe_save_config(cfg)
        sig = getattr(self.state, "configChanged", None)
        if sig is not None and hasattr(sig, "emit"):
            try:
                sig.emit()
            except Exception:
                pass
        self._populate_saved()
        self._update_buttons()

    def _set_home_selected(self) -> None:
        loc = self._selected_saved()
        if loc is None:
            return
        lid = getattr(loc, "id", "")
        fn = getattr(self.state, "set_home_location", None)
        try:
            if callable(fn):
                fn(lid)
            cfg = getattr(self.state, "config", None)
            if cfg is not None:
                cfg.home_location_id = lid
            for row in self._saved_locations():
                try:
                    row.is_home = getattr(row, "id", "") == lid
                except Exception:
                    pass
            self._persist_manage()
            self.status_label.setText(f"Home location set to {self._label_of(loc)}.")
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Could not set home location: {exc}")

    def _pin_selected(self) -> None:
        loc = self._selected_saved()
        if loc is None:
            return
        lid = getattr(loc, "id", "")
        new_value = not bool(getattr(loc, "pinned", True))
        fn = getattr(self.state, "pin_location", None)
        try:
            if callable(fn):
                fn(lid, pinned=new_value)
            try:
                loc.pinned = new_value
            except Exception:
                pass
            self._persist_manage()
            self.status_label.setText(f"{self._label_of(loc)} {'pinned' if new_value else 'unpinned'}.")
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Could not update pin: {exc}")

    def _delete_selected(self) -> None:
        loc = self._selected_saved()
        if loc is None:
            return
        lid = getattr(loc, "id", "")
        fn = getattr(self.state, "remove_saved_location", None)
        try:
            if callable(fn):
                fn(lid)
            else:
                cfg = getattr(self.state, "config", None)
                if cfg is not None:
                    cfg.saved_locations = [x for x in getattr(cfg, "saved_locations", [])
                                            if getattr(x, "id", "") != lid]
                    _safe_save_config(cfg)
                try:
                    self.state.saved_locations = [x for x in self._saved_locations()
                                                  if getattr(x, "id", "") != lid]
                except Exception:
                    pass
            self._populate_saved()
            self._update_buttons()
            cfg_sig = getattr(self.state, "locationsChanged", None)
            if cfg_sig is not None and hasattr(cfg_sig, "emit"):
                try:
                    cfg_sig.emit()
                except Exception:
                    pass
            self.status_label.setText(f"Removed {self._label_of(loc)} from saved locations.")
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Could not delete location: {exc}")

    def _move_selected(self, delta: int) -> None:
        row = self.saved_list.currentRow()
        rows = self._saved_locations()
        target = row + delta
        if row < 0 or not (0 <= target < len(rows)):
            return
        ids = [getattr(x, "id", "") for x in rows]
        ids[row], ids[target] = ids[target], ids[row]
        fn = getattr(self.state, "reorder_locations", None)
        try:
            if callable(fn):
                fn(ids)
            else:
                reordered = [next(x for x in rows if getattr(x, "id", "") == lid) for lid in ids]
                cfg = getattr(self.state, "config", None)
                if cfg is not None:
                    cfg.saved_locations = reordered
                    _safe_save_config(cfg)
                try:
                    self.state.saved_locations = reordered
                except Exception:
                    pass
            self._populate_saved()
            self.saved_list.setCurrentRow(target)
            self._update_buttons()
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"Could not reorder locations: {exc}")


# ---------------------------------------------------------------------------
# Workstation shell visuals: vector nav icons, compact telemetry rail
# ---------------------------------------------------------------------------
def _coords_text(lat: float, lon: float) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.4f}°{ns}, {abs(lon):.4f}°{ew}"


def _header_location_text(loc, state) -> str:
    """Rich switcher label: CITY, ST (RADAR_ID) · lat, lon."""
    name = str(getattr(loc, "name", "") or getattr(loc, "label", "") or "Location")
    region = str(getattr(loc, "region", "") or "")
    sample = bool(getattr(loc, "sample", False) or getattr(loc, "is_sample", False))
    lat = float(getattr(loc, "lat", 0.0) or 0.0)
    lon = float(getattr(loc, "lon", 0.0) or 0.0)
    if sample:
        return f"SAMPLE: {name} (fixture) · {_coords_text(lat, lon)}"
    title = f"{name.upper()}, {region.upper()}" if region else name.upper()
    station = ""
    radars = getattr(loc, "nearest_radars", None) or []
    if radars:
        station = str(getattr(radars[0], "station_id", "") or "")
    if not station and loc is getattr(state, "place", None):
        sites = getattr(state, "radar_sites", None) or []
        if sites:
            station = str(getattr(sites[0], "station_id", "") or "")
    tag = f" ({station})" if station else ""
    return f"{title}{tag} · {_coords_text(lat, lon)}"


def _nav_pixmap(kind: str, color: str, size: int = 16) -> QPixmap:
    """Paint a crisp custom vector glyph for a navigation tab (no emoji)."""
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color), 1.45)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    s = float(size)
    c = QPointF(s / 2.0, s / 2.0)
    if kind == "today":
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(c, s * 0.17, s * 0.17)
        p.setPen(pen)
        for i in range(8):
            ang = math.radians(i * 45)
            r1, r2 = s * 0.27, s * 0.40
            p.drawLine(QPointF(c.x() + math.cos(ang) * r1, c.y() + math.sin(ang) * r1),
                       QPointF(c.x() + math.cos(ang) * r2, c.y() + math.sin(ang) * r2))
    elif kind == "radar":
        for r in (0.20, 0.35, 0.49):
            p.drawEllipse(c, s * r, s * r)
        p.setPen(QPen(QColor(color), 1.7))
        p.drawLine(c, QPointF(c.x() + s * 0.24, c.y() - s * 0.30))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(c, s * 0.07, s * 0.07)
    elif kind == "storm":
        pts = []
        for i in range(6):
            ang = math.radians(i * 60 - 90)
            pts.append(QPointF(c.x() + math.cos(ang) * s * 0.44, c.y() + math.sin(ang) * s * 0.44))
        p.drawPolygon(QPolygonF(pts))
        p.drawLine(QPointF(c.x(), c.y() - s * 0.44), c)
        p.setPen(QPen(QColor(color), 1.2))
        p.drawLine(c, QPointF(c.x() - s * 0.38, c.y() + s * 0.22))
        p.drawLine(c, QPointF(c.x() + s * 0.38, c.y() + s * 0.22))
    elif kind == "ai":
        p.drawRoundedRect(QRectF(s * 0.14, s * 0.20, s * 0.72, s * 0.48), s * 0.15, s * 0.15)
        p.drawLine(QPointF(s * 0.34, s * 0.68), QPointF(s * 0.25, s * 0.88))
        p.drawLine(QPointF(s * 0.25, s * 0.88), QPointF(s * 0.50, s * 0.70))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        for dx in (-0.16, 0.0, 0.16):
            p.drawEllipse(QPointF(c.x() + s * dx, s * 0.44), s * 0.038, s * 0.038)
    elif kind == "replays":
        p.drawArc(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68), 40 * 16, 290 * 16)
        p.drawLine(c, QPointF(c.x(), s * 0.28))
        p.drawLine(c, QPointF(c.x() + s * 0.20, c.y() + s * 0.08))
        p.drawLine(QPointF(s * 0.16, s * 0.34), QPointF(s * 0.12, s * 0.50))
        p.drawLine(QPointF(s * 0.16, s * 0.34), QPointF(s * 0.31, s * 0.40))
    else:  # settings gear
        p.drawEllipse(c, s * 0.21, s * 0.21)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(c, s * 0.055, s * 0.055)
        p.setPen(pen)
        for i in range(8):
            ang = math.radians(i * 45)
            p.drawLine(QPointF(c.x() + math.cos(ang) * s * 0.31, c.y() + math.sin(ang) * s * 0.31),
                       QPointF(c.x() + math.cos(ang) * s * 0.43, c.y() + math.sin(ang) * s * 0.43))
    p.end()
    return pm


class NavTabButton(QPushButton):
    """Icon navigation tab with a glowing teal bottom indicator when active."""

    def __init__(self, key: str, label: str, parent=None):
        super().__init__(label, parent)
        self.nav_key = key
        self.setCursor(Qt.PointingHandCursor)
        self.setProperty("role", "nav")
        self.setProperty("active", "false")
        self.setIconSize(QSize(15, 15))
        self.setMinimumHeight(32)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._apply_icon(False)

    def _apply_icon(self, active: bool) -> None:
        color = ACCENT if active else "#8ea4bd"
        self.setIcon(QIcon(_nav_pixmap(self.nav_key, color)))

    def set_active(self, active: bool) -> None:
        active = bool(active)
        self.setProperty("active", "true" if active else "false")
        self._apply_icon(active)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.property("active") == "true":
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(ACCENT))
            w = max(22.0, self.width() - 20.0)
            p.drawRoundedRect(QRectF((self.width() - w) / 2.0, self.height() - 3.2, w, 2.4), 1.2, 1.2)
            p.end()


class _WarnGlyph(QWidget):
    """Small painted severe-weather triangle glyph."""

    def __init__(self, color: str = SEVERE_AMBER, size: int = 16, parent=None):
        super().__init__(parent)
        self._color = color
        self.setFixedSize(size, size)

    def set_color(self, color: str) -> None:
        self._color = color
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = float(self.width())
        path = QPainterPath()
        path.moveTo(s * 0.5, s * 0.10)
        path.lineTo(s * 0.94, s * 0.86)
        path.lineTo(s * 0.06, s * 0.86)
        path.closeSubpath()
        p.setPen(QPen(QColor(self._color), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        fill = QColor(self._color)
        fill.setAlpha(34)
        p.setBrush(fill)
        p.drawPath(path)
        p.setPen(QPen(QColor(self._color), 1.6, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(s * 0.5, s * 0.36), QPointF(s * 0.5, s * 0.58))
        p.drawPoint(QPointF(s * 0.5, s * 0.72))
        p.end()


def _cell_tracks(state, hosts=()) -> list:
    for owner in (state, *hosts):
        if owner is None:
            continue
        for attr in ("storm_cells", "cell_tracks", "tracked_cells"):
            try:
                val = getattr(owner, attr, None)
            except Exception:
                val = None
            if callable(val):
                try:
                    val = val()
                except Exception:
                    val = None
            if isinstance(val, (list, tuple)) and val:
                return list(val)
    return []


def _lightning_strikes(state, hosts=()) -> list:
    for owner in (state, *hosts):
        if owner is None:
            continue
        for attr in ("lightning_strikes", "recent_strikes", "lightning_snapshot", "lightning"):
            try:
                val = getattr(owner, attr, None)
            except Exception:
                val = None
            if callable(val):
                try:
                    val = val()
                except Exception:
                    val = None
            if isinstance(val, (list, tuple)):
                return list(val)
            strikes = getattr(val, "strikes", None)
            if strikes is not None:
                try:
                    return list(strikes)
                except TypeError:
                    pass
    return []


def _spc_risk(state):
    for attr in ("spc_location_risk", "location_risk", "spc_risk"):
        try:
            val = getattr(state, attr, None)
        except Exception:
            val = None
        if val is not None and (hasattr(val, "day1_label") or isinstance(val, dict)):
            return val
    return None


class _SparklineWidget(QWidget):
    """Compact 48-hour temperature spline with precipitation-probability wave."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._temps: list[float | None] = []
        self._pops: list[float | None] = []
        self._times: list = []
        self._tz = "UTC"

    def set_data(self, hourly, tz=None) -> None:
        temps: list[float | None] = []
        pops: list[float | None] = []
        times: list = []
        for hr in list(hourly or [])[:24]:
            t = getattr(hr, "temperature_f", None)
            temps.append(None if t is None else float(t))
            p = getattr(hr, "pop_percent", None)
            pops.append(None if p is None else float(p))
            times.append(getattr(hr, "start", None))
        self._temps, self._pops, self._times, self._tz = temps, pops, times, tz or "UTC"
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = float(self.width()), float(self.height())
        vals = [(i, v) for i, v in enumerate(self._temps) if v is not None]
        if len(vals) < 2 or w < 40 or h < 30:
            f = p.font()
            f.setPointSizeF(7.5)
            p.setFont(f)
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "48-hour trend needs hourly data")
            p.end()
            return
        ml, mr, mt, mb = 6.0, 6.0, 11.0, 15.0
        x0, x1 = ml, max(ml + 1.0, w - mr)
        y0, y1 = mt, max(mt + 1.0, h - mb)
        vmin = min(v for _, v in vals)
        vmax = max(v for _, v in vals)
        if vmax - vmin < 1.0:
            vmin -= 1.0
            vmax += 1.0
        n = len(self._temps)

        def pt(i: int, v: float) -> QPointF:
            x = x0 + (x1 - x0) * (i / max(1, n - 1))
            y = y1 - (y1 - y0) * ((v - vmin) / (vmax - vmin))
            return QPointF(x, y)

        pts = [pt(i, v) for i, v in vals]
        path = QPainterPath(pts[0])
        for a, b in zip(pts, pts[1:]):
            midx = (a.x() + b.x()) / 2.0
            path.cubicTo(QPointF(midx, a.y()), QPointF(midx, b.y()), b)
        fill = QPainterPath(path)
        fill.lineTo(QPointF(pts[-1].x(), y1))
        fill.lineTo(QPointF(pts[0].x(), y1))
        fill.closeSubpath()
        grad = QLinearGradient(0, y0, 0, y1)
        top = QColor(ACCENT)
        top.setAlpha(86)
        bot = QColor(ACCENT)
        bot.setAlpha(4)
        grad.setColorAt(0.0, top)
        grad.setColorAt(1.0, bot)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(grad))
        p.drawPath(fill)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(ACCENT), 1.8))
        p.drawPath(path)
        if any(v is not None and v > 0 for v in self._pops):
            ppop = []
            for i, v in enumerate(self._pops):
                val = 0.0 if v is None else max(0.0, min(100.0, float(v)))
                ppop.append(QPointF(x0 + (x1 - x0) * i / max(1, n - 1), y1 - (y1 - y0) * (val / 100.0)))
            if len(ppop) >= 2:
                wpath = QPainterPath(ppop[0])
                for a, b in zip(ppop, ppop[1:]):
                    midx = (a.x() + b.x()) / 2.0
                    wpath.cubicTo(QPointF(midx, a.y()), QPointF(midx, b.y()), b)
                p.setPen(QPen(QColor(56, 189, 248, 185), 1.25))
                p.drawPath(wpath)
        small = p.font()
        small.setPointSizeF(6.8)
        p.setFont(small)
        p.setPen(QColor(TEXT_MUTED))
        p.drawText(QRectF(0, 0, w - 2, mt + 1), Qt.AlignRight | Qt.AlignVCenter, f"{vmax:.0f}°")
        p.drawText(QRectF(0, y1 - 1, w - 2, 11), Qt.AlignRight | Qt.AlignVCenter, f"{vmin:.0f}°")
        for i, align in ((0, Qt.AlignLeft), (n - 1, Qt.AlignRight)):
            t = self._times[i] if i < len(self._times) else None
            if t is None:
                continue
            loc = to_local(t, self._tz)
            if loc is None:
                continue
            label = loc.strftime("%I%p").lstrip("0")
            p.drawText(QRectF(x0, h - 12, x1 - x0, 11), align | Qt.AlignVCenter, label)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(ACCENT))
        p.drawEllipse(pts[-1], 2.3, 2.3)
        p.end()


class _HeatBarWidget(QWidget):
    """Segmented hourly suitability heatbar (emerald / teal / amber / crimson)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hourly: list = []
        self._best = None
        self._tz = "UTC"
        self.setToolTip(
            "Hourly suitability for the dry-window solver: green = low rain chance, "
            "amber = moderate, crimson = high. Outlined blocks are the best window."
        )

    def set_data(self, hourly, best=None, tz=None) -> None:
        self._hourly = list(hourly or [])
        self._best = best
        self._tz = tz or "UTC"
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = float(self.width()), float(self.height())
        if w < 20 or h < 18:
            p.end()
            return
        now = utcnow()
        entries: list = []
        for hr in self._hourly[:24]:
            end = to_utc(getattr(hr, "end", None)) if getattr(hr, "end", None) else None
            if end is not None and end <= now:
                continue
            entries.append(hr)
            if len(entries) >= 12:
                break
        if not entries and self._hourly:
            entries = self._hourly[:12]
        total = 12
        gap = 2.0
        seg_w = max(2.0, (w - gap * (total - 1)) / total)
        bar_y, bar_h = 1.0, 11.0
        bs = getattr(self._best, "start_local", None) if self._best is not None else None
        be = getattr(self._best, "end_local", None) if self._best is not None else None
        for i in range(total):
            x = i * (seg_w + gap)
            rect = QRectF(x, bar_y, seg_w, bar_h)
            pop = getattr(entries[i], "pop_percent", None) if i < len(entries) else None
            if pop is None:
                col = QColor("#1b2838")
            elif pop <= 15:
                col = QColor(LIVE_GREEN)
            elif pop <= 30:
                col = QColor(ACCENT)
            elif pop <= 50:
                col = QColor(SEVERE_AMBER)
            else:
                col = QColor(LIVE_RED)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(rect, 1.5, 1.5)
            if bs is not None and be is not None and i < len(entries):
                loc = to_local(getattr(entries[i], "start", None), self._tz)
                if loc is not None and bs <= loc < be:
                    p.setPen(QPen(QColor(TEXT_PRIMARY), 1.1))
                    p.setBrush(Qt.NoBrush)
                    p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 2.0, 2.0)
        small = p.font()
        small.setPointSizeF(6.8)
        p.setFont(small)
        p.setPen(QColor(TEXT_MUTED))
        for i in range(0, total, 3):
            if i >= len(entries):
                continue
            loc = to_local(getattr(entries[i], "start", None), self._tz)
            if loc is None:
                continue
            x = i * (seg_w + gap)
            p.drawText(QRectF(x - 4, bar_y + bar_h + 2, max(34.0, seg_w * 3), 12),
                       Qt.AlignLeft | Qt.AlignVCenter, loc.strftime("%I%p").lstrip("0"))
        p.end()


class TelemetryRail(QWidget):
    """Persistent compact left rail: conditions, alert/SPC, dry window, 48h sparkline."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._presets: list = []
        self._active_alert = None
        self._result = None
        self.setObjectName("telemetryRail")
        self.setMinimumWidth(250)
        self.setMaximumWidth(380)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self._build()
        for sig_name, slot in (
            ("snapshotChanged", self.refresh),
            ("alertsChanged", self.refresh),
            ("supplementalChanged", self.refresh),
            ("locationsChanged", self.refresh),
            ("configChanged", self.refresh),
            ("appModeChanged", lambda *_: self.refresh()),
            ("weatherBusy", lambda *_: self.refresh()),
        ):
            sig = getattr(state, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(slot)
                except Exception:
                    pass
        self.dry_combo.currentTextChanged.connect(lambda *_: self._refresh_dry(getattr(self.state, "snapshot", None)))
        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(30_000)
        self._countdown_timer.timeout.connect(self._update_countdown)
        self._countdown_timer.start()
        self.refresh()

    # ---- construction -------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)
        root.addWidget(self._build_conditions())
        root.addWidget(self._build_alert())
        root.addWidget(self._build_dry())
        root.addWidget(self._build_spark())
        root.addStretch(1)

    @staticmethod
    def _metric(grid: QGridLayout, col: int, caption: str) -> QLabel:
        cap = QLabel(caption)
        cap.setObjectName("small")
        cap.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 9px; letter-spacing: 0.6px;")
        val = QLabel("—")
        val.setObjectName("telemetry")
        val.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px; font-weight: 600;")
        grid.addWidget(cap, 0, col)
        grid.addWidget(val, 1, col)
        grid.setColumnStretch(col, 1)
        return val

    def _build_conditions(self) -> QFrame:
        card = QFrame()
        card.setObjectName("cardGlass")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(6)
        title = QLabel("CURRENT CONDITIONS")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        self.rail_mode_pill = Pill("—", "muted")
        head.addWidget(self.rail_mode_pill)
        lay.addLayout(head)
        self.temp_label = QLabel("—°F")
        self.temp_label.setStyleSheet(
            f"font-size: 34px; font-weight: 600; color: {TEXT_PRIMARY}; letter-spacing: -1.2px;"
        )
        lay.addWidget(self.temp_label)
        self.cond_label = QLabel("Waiting for conditions")
        self.cond_label.setObjectName("muted")
        self.cond_label.setWordWrap(True)
        lay.addWidget(self.cond_label)
        self.feels_label = QLabel("")
        self.feels_label.setObjectName("small")
        lay.addWidget(self.feels_label)
        self.wind_label = QLabel("Wind —")
        self.wind_label.setObjectName("telemetry")
        self.wind_label.setWordWrap(True)
        self.wind_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        lay.addWidget(self.wind_label)
        grid = QGridLayout()
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(1)
        self.humidity_val = self._metric(grid, 0, "HUMIDITY")
        self.dew_val = self._metric(grid, 1, "DEW POINT")
        self.pressure_val = self._metric(grid, 2, "BAROMETER")
        lay.addLayout(grid)
        pills = QHBoxLayout()
        pills.setContentsMargins(0, 4, 0, 0)
        pills.setSpacing(5)
        self.uv_pill = Pill("UV —", "muted")
        self.aqi_pill = Pill("AQI —", "muted")
        self.spc_pill = Pill("SPC —", "muted")
        self.spc_pill.setVisible(False)
        for pill in (self.uv_pill, self.aqi_pill, self.spc_pill):
            pills.addWidget(pill)
        pills.addStretch(1)
        lay.addLayout(pills)
        return card

    def _build_alert(self) -> QFrame:
        self.alert_card = QFrame()
        self.alert_card.setObjectName("cardGlass")
        lay = QVBoxLayout(self.alert_card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(7)
        self.alert_glyph = _WarnGlyph(SEVERE_AMBER, 15)
        head.addWidget(self.alert_glyph, 0, Qt.AlignTop)
        self.alert_title = QLabel("No active alerts")
        self.alert_title.setWordWrap(True)
        self.alert_title.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {TEXT_PRIMARY};")
        head.addWidget(self.alert_title, 1)
        lay.addLayout(head)
        self.alert_meta = QLabel("Official NWS alerts")
        self.alert_meta.setObjectName("small")
        self.alert_meta.setWordWrap(True)
        lay.addWidget(self.alert_meta)
        self.alert_countdown = QLabel("")
        self.alert_countdown.setStyleSheet(f"font-size: 11px; font-weight: 650; color: {SEVERE_AMBER};")
        self.alert_countdown.setVisible(False)
        lay.addWidget(self.alert_countdown)
        self.cell_pill = Pill("", "amber")
        self.cell_pill.setVisible(False)
        lay.addWidget(self.cell_pill, 0, Qt.AlignLeft)
        self.alert_card.setToolTip("Most significant active official NWS alert for the selected location.")
        return self.alert_card

    def _build_dry(self) -> QFrame:
        card = QFrame()
        card.setObjectName("cardGlass")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(4)
        title = QLabel("CUSTOM DRY-WINDOW SOLVER")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        self.dry_combo = QComboBox()
        self.dry_combo.setObjectName("railDryPreset")
        self.dry_combo.setToolTip("Active dry-window preset. Edit presets in Today.")
        self.dry_combo.setAccessibleName("Dry-window preset")
        lay.addWidget(self.dry_combo)
        self.dry_headline = QLabel("—")
        self.dry_headline.setWordWrap(True)
        self.dry_headline.setStyleSheet(f"font-size: 15px; font-weight: 750; color: {ACCENT}; letter-spacing: 0.2px;")
        lay.addWidget(self.dry_headline)
        self.dry_range = QLabel("")
        self.dry_range.setObjectName("small")
        self.dry_range.setWordWrap(True)
        lay.addWidget(self.dry_range)
        self.heatbar = _HeatBarWidget(self)
        self.heatbar.setFixedHeight(34)
        lay.addWidget(self.heatbar)
        return card

    def _build_spark(self) -> QFrame:
        card = QFrame()
        card.setObjectName("cardGlass")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 8)
        lay.setSpacing(2)
        head = QHBoxLayout()
        title = QLabel("COMPACT 48-HOUR")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        sub = QLabel("Temp · Precip")
        sub.setObjectName("small")
        head.addWidget(sub)
        lay.addLayout(head)
        self.sparkline = _SparklineWidget(self)
        self.sparkline.setFixedHeight(82)
        self.sparkline.setToolTip("Next 24 hourly periods: temperature spline and precipitation probability wave.")
        lay.addWidget(self.sparkline)
        return card

    # ---- refresh ------------------------------------------------------
    def refresh(self, *args) -> None:
        snap = getattr(self.state, "snapshot", None)
        sup = getattr(self.state, "supplemental", None)
        if sup is None and snap is not None:
            sup = getattr(snap, "supplemental", None)
        self._refresh_mode()
        self._refresh_conditions(snap, sup)
        self._refresh_alert(snap)
        self._refresh_dry(snap)
        self._refresh_spark(snap)

    def _refresh_mode(self) -> None:
        try:
            label = self.state.mode_label()
        except Exception:
            label = "NO DATA"
        value = {
            "LIVE": "live",
            "CACHED": "amber",
            "SAMPLE DATA": "amber",
            "REPLAY MODE": "amber",
            "REPLAY": "amber",
            "ERROR": "red",
        }.get(label, "muted")
        short = {
            "SAMPLE DATA": "SAMPLE",
            "REPLAY MODE": "REPLAY",
            "NO DATA": "NO DATA",
        }.get(label, label)
        if getattr(self.state, "offline", False) and short == "LIVE":
            short = "OFFLINE"
        self.rail_mode_pill.set_state(short, value)
        self.rail_mode_pill.setToolTip(f"Data mode: {label}")

    def _refresh_conditions(self, snap, sup) -> None:
        cur = getattr(snap, "current", None) if snap is not None else None
        hourly = list(getattr(snap, "hourly", None) or []) if snap is not None else []
        if cur is not None:
            temp = getattr(cur, "temperature_f", None)
            self.temp_label.setText(f"{float(temp):.0f}°F" if temp is not None else "—°F")
            cond = getattr(cur, "text_description", "") or getattr(cur, "short_forecast", "") or ""
            if not cond and hourly:
                cond = getattr(hourly[0], "short_forecast", "") or ""
            self.cond_label.setText(cond or "Conditions available")
            feels = getattr(cur, "feels_like_f", None)
            if feels is None and hourly:
                feels = getattr(hourly[0], "feels_like_f", None)
            self.feels_label.setText(f"Feels like {float(feels):.0f}°F" if feels is not None else "")
            self.feels_label.setVisible(bool(self.feels_label.text()))
            wind = getattr(cur, "wind_speed_mph", None)
            gust = getattr(cur, "wind_gust_mph", None)
            wtext = str(getattr(cur, "wind_speed_text", "") or "")
            if wind is not None:
                wtxt = wtext or f"{float(wind):.0f} mph"
                if gust:
                    wtxt += f"  (Gusts {float(gust):.0f} mph)"
            else:
                wtxt = wtext or "Wind —"
            self.wind_label.setText(wtxt)
            hum = getattr(cur, "humidity_percent", None)
            self.humidity_val.setText(f"{float(hum):.0f}%" if hum is not None else "—")
            dew = getattr(cur, "dewpoint_f", None)
            self.dew_val.setText(f"{float(dew):.0f}°F" if dew is not None else "—")
            pres = getattr(cur, "pressure_inhg", None)
            self.pressure_val.setText(f"{float(pres):.2f} inHg" if pres is not None else "—")
        else:
            loading = bool(getattr(self.state, "weather_loading", False))
            self.temp_label.setText("—°F")
            self.cond_label.setText("Loading conditions…" if loading else "No observation available")
            self.feels_label.setVisible(False)
            self.wind_label.setText("Wind —")
            for lbl in (self.humidity_val, self.dew_val, self.pressure_val):
                lbl.setText("—")
        uv = getattr(sup, "uv_index", None) if sup is not None else None
        if uv is not None:
            uv_val = float(uv)
            cat = ("Low" if uv_val < 3 else "Moderate" if uv_val < 6 else "High" if uv_val < 8
                   else "Very High" if uv_val < 11 else "Extreme")
            self.uv_pill.set_state(f"UV {uv_val:.0f} {cat}",
                                   "live" if cat == "Low" else "amber" if cat in {"Moderate", "High"} else "red")
        else:
            self.uv_pill.set_state("UV —", "muted")
        aqi = getattr(sup, "us_aqi", None) if sup is not None else None
        if aqi is not None:
            aqi_val = int(aqi)
            if aqi_val <= 50:
                cat, aqi_tone = "Good", "live"
            elif aqi_val <= 100:
                cat, aqi_tone = "Moderate", "amber"
            elif aqi_val <= 150:
                cat, aqi_tone = "USG", "amber"
            elif aqi_val <= 200:
                cat, aqi_tone = "Unhealthy", "red"
            elif aqi_val <= 300:
                cat, aqi_tone = "Very Unhealthy", "red"
            else:
                cat, aqi_tone = "Hazardous", "red"
            self.aqi_pill.set_state(f"AQI {aqi_val} {cat}", aqi_tone)
        else:
            self.aqi_pill.set_state("AQI —", "muted")
        risk = _spc_risk(self.state)
        day1 = None
        if risk is not None:
            day1 = risk.get("day1_label") if isinstance(risk, dict) else getattr(risk, "day1_label", None)
        if day1:
            label = str(day1).upper()
            spc_tone = ("live" if label in {"TSTM", "MRGL"} else "amber" if label in {"SLGT", "ENH"}
                        else "red" if label in {"MDT", "HIGH"} else "muted")
            self.spc_pill.set_state(f"SPC D1 · {label}", spc_tone)
            tags = risk.get("active_prob_tags") if isinstance(risk, dict) else getattr(risk, "active_prob_tags", None)
            tip = "Official NOAA SPC Day 1 convective outlook for this location."
            if tags:
                tip += " Probabilities: " + ", ".join(str(t) for t in tags) + "."
            self.spc_pill.setToolTip(tip)
            self.spc_pill.setVisible(True)
        else:
            self.spc_pill.setVisible(False)

    def _refresh_alert(self, snap) -> None:
        feed = getattr(self.state, "alerts", None)
        active: list = []
        if feed is not None:
            try:
                active = list(feed.current_alerts())
            except Exception:
                active = []

        def _prio(a) -> int:
            ev = str(getattr(a, "event", "")).lower()
            if "tornado warning" in ev:
                return 6
            if "severe thunderstorm warning" in ev:
                return 5
            if "flash flood warning" in ev:
                return 4
            if "warning" in ev:
                return 3
            if "watch" in ev:
                return 2
            if "advisory" in ev:
                return 1
            return 0

        if active:
            alert = max(active, key=_prio)
            self.alert_card.setObjectName("severeCard")
            self.alert_glyph.set_color(SEVERE_AMBER)
            self.alert_title.setText(str(getattr(alert, "event", "Weather alert")))
            aid = str(getattr(alert, "id", "") or "")
            short_id = aid.split(":")[-1] if aid else ""
            tz = (getattr(snap, "timezone", None) if snap is not None else None) \
                or getattr(getattr(snap, "location", None), "timezone", None) \
                or getattr(getattr(self.state, "place", None), "timezone", None)
            exp = getattr(alert, "expires", None) or getattr(alert, "ends", None)
            parts = []
            if short_id:
                parts.append(f"#{short_id}")
            if exp is not None:
                parts.append(f"EXP {format_local(exp, tz, '%I:%M %p %Z').lstrip('0')}")
            self.alert_meta.setText(" · ".join(parts) or str(getattr(alert, "area_desc", "") or "Official NWS alert"))
            self._active_alert = alert
            self.alert_countdown.setVisible(True)
            self._update_countdown()
        else:
            self.alert_card.setObjectName("cardGlass")
            self.alert_glyph.set_color(TEXT_MUTED)
            state_txt = str(getattr(feed, "state", "unavailable")) if feed is not None else "unavailable"
            quiet = state_txt in {"active", "none", "sample", "replay"}
            self.alert_title.setText("No active alerts" if quiet else "Alerts unavailable")
            self.alert_meta.setText(f"Official NWS alerts · {state_txt}")
            self.alert_countdown.setVisible(False)
            self._active_alert = None
        self.alert_card.style().unpolish(self.alert_card)
        self.alert_card.style().polish(self.alert_card)
        self.alert_card.update()
        tracks = _cell_tracks(self.state)
        eta_tracks = [t for t in tracks if getattr(t, "eta_minutes", None) is not None]
        if eta_tracks:
            t = min(eta_tracks, key=lambda x: float(getattr(x, "eta_minutes", 0) or 0))
            cid = str(getattr(t, "cell_id", "") or "CELL")
            peak = float(getattr(t, "peak_dbz", 0) or 0)
            eta = float(t.eta_minutes)
            self.cell_pill.set_state(f"CELL {cid} · {peak:.0f} dBZ · ETA {eta:.0f}m", "amber")
            self.cell_pill.setToolTip(
                f"Tracked storm cell approaching: {cid}, peak {peak:.0f} dBZ, ETA {eta:.0f} min."
            )
            self.cell_pill.setVisible(True)
        else:
            self.cell_pill.setVisible(False)

    def _update_countdown(self) -> None:
        alert = self._active_alert
        if alert is None:
            return
        exp = getattr(alert, "expires", None) or getattr(alert, "ends", None)
        if exp is None:
            self.alert_countdown.setVisible(False)
            return
        try:
            from ..util import human_duration
            secs = (to_utc(exp) - utcnow()).total_seconds()
        except Exception:
            self.alert_countdown.setVisible(False)
            return
        if secs <= 0:
            self.alert_countdown.setText("Expired")
            self.alert_countdown.setStyleSheet(f"font-size: 11px; font-weight: 650; color: {TEXT_MUTED};")
        else:
            self.alert_countdown.setText(f"{human_duration(secs)} remaining")
            self.alert_countdown.setStyleSheet(f"font-size: 11px; font-weight: 650; color: {SEVERE_AMBER};")

    def _sync_presets(self) -> None:
        try:
            from ..contracts import DEFAULT_DRY_WINDOW_PRESETS, DryWindowPreset
        except Exception:
            return
        cfg = getattr(self.state, "config", None)
        raw = getattr(cfg, "dry_window_presets", None) if cfg is not None else None
        presets: list = []
        if raw:
            for item in raw:
                if isinstance(item, DryWindowPreset):
                    presets.append(item)
                elif isinstance(item, dict):
                    try:
                        presets.append(DryWindowPreset(**item))
                    except TypeError:
                        pass
        if not presets:
            presets = list(DEFAULT_DRY_WINDOW_PRESETS)
        names = [p.name for p in presets]
        active = str(getattr(cfg, "active_dry_window_preset", "") or "") if cfg is not None else ""
        current = [self.dry_combo.itemText(i) for i in range(self.dry_combo.count())]
        if names != current:
            self.dry_combo.blockSignals(True)
            self.dry_combo.clear()
            self.dry_combo.addItems(names)
            self.dry_combo.blockSignals(False)
        if active not in names and names:
            active = names[0]
        idx = self.dry_combo.findText(active)
        if idx >= 0 and idx != self.dry_combo.currentIndex():
            self.dry_combo.blockSignals(True)
            self.dry_combo.setCurrentIndex(idx)
            self.dry_combo.blockSignals(False)
        self._presets = presets

    def _refresh_dry(self, snap) -> None:
        self._sync_presets()
        hourly = list(getattr(snap, "hourly", None) or []) if snap is not None else []
        if not hourly:
            self._result = None
            self.dry_headline.setText("No forecast periods available")
            self.dry_headline.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {TEXT_SECONDARY};")
            self.dry_range.setText("The solver needs hourly rain chance, wind and temperature.")
            self.heatbar.set_data([], None, "UTC")
            return
        preset = next((p for p in self._presets if p.name == self.dry_combo.currentText()), None)
        tz = (getattr(snap, "timezone", "") or getattr(getattr(snap, "location", None), "timezone", "") or "UTC")
        try:
            from ..analysis.dry_window import find_driest_two_hour_window
            result = find_driest_two_hour_window(
                hourly,
                getattr(getattr(snap, "location", None), "label", ""),
                tz,
                now=utcnow(),
                source_url=getattr(getattr(snap, "forecast_status", None), "url", "") or "",
                mode=getattr(snap, "mode", "live"),
                preset=preset,
            )
        except Exception:
            result = None
        self._result = result
        best = getattr(result, "best", None) if result is not None else None
        if best is not None:
            score = max(0, min(100, int(round(100.0 - float(getattr(best, "max_pop", 0.0) or 0.0)))))
            color = LIVE_GREEN if score >= 70 else SEVERE_AMBER if score >= 40 else LIVE_RED
            self.dry_headline.setText(f"{score}% FAVORABLE WINDOW")
            self.dry_headline.setStyleSheet(f"font-size: 15px; font-weight: 750; color: {color}; letter-spacing: 0.2px;")
            start_l = getattr(best, "start_local", None)
            end_l = getattr(best, "end_local", None)

            def _clock(dt) -> str:
                return dt.strftime("%I:%M %p").lstrip("0") if dt is not None else "—"

            max_pop = float(getattr(best, "max_pop", 0.0) or 0.0)
            self.dry_range.setText(f"{_clock(start_l)} – {_clock(end_l)} · max rain chance {max_pop:.0f}%")
            tip = "\n".join(x for x in (
                str(getattr(result, "headline", "") or ""),
                str(getattr(result, "explanation", "") or ""),
                "Favorable score = 100 minus the lowest forecast rain chance in the window; not a guarantee.",
            ) if x)
            self.dry_headline.setToolTip(tip)
            self.heatbar.set_data(hourly, best, tz)
        elif result is not None:
            self.dry_headline.setText(str(getattr(result, "headline", "") or "No favorable window"))
            self.dry_headline.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {SEVERE_AMBER};")
            self.dry_range.setText(str(getattr(result, "explanation", "") or "")[:170])
            self.heatbar.set_data(hourly, None, tz)
        else:
            self.dry_headline.setText("Dry-window solver unavailable")
            self.dry_headline.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {TEXT_SECONDARY};")
            self.dry_range.setText("")
            self.heatbar.set_data([], None, tz)

    def _refresh_spark(self, snap) -> None:
        hourly = list(getattr(snap, "hourly", None) or []) if snap is not None else []
        tz = (getattr(snap, "timezone", "") if snap is not None else "") \
            or getattr(getattr(snap, "location", None), "timezone", None) or "UTC"
        self.sparkline.set_data(hourly[:24], tz)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._ai_visible = True
        self._syncing_ai = False
        self._syncing_location = False
        self._force_quit = False
        self._closed = False
        self._ai_place_id = getattr(getattr(self.state, "place", None), "id", "")
        self._active_nav_key = getattr(self.state, "workspace", "today") or "today"
        self.freshness_label: QLabel | None = None
        self.tray_icon: QSystemTrayIcon | None = None
        self.tray_menu: QMenu | None = None
        self.last_notification: tuple[str, str] | None = None
        self.last_poll_status = ""
        self._runtime_poll = {
            "poll_alerts_seconds": 120,
            "poll_radar_seconds": 300,
            "poll_forecast_seconds": 600,
        }
        self._notified_alerts: set[tuple] = set()
        self._notified_forecast: set[str] = set()
        self._dispatch_deduper = None
        self.last_dispatch_results: list[dict] = []
        self._location_dialog: LocationDialog | None = None
        self._settings_dialog: SettingsDialog | None = None
        self._watch_dialog = None
        self._apply_current_theme()
        self._geo_jobs: set = set()
        self.setWindowTitle(f"{APP_NAME} — {APP_LONG_NAME}")
        self.setWindowIcon(logo_pixmap(128))
        self.resize(1500, 950)
        self.setMinimumSize(1120, 680)
        self._build()
        self._wire()
        self._footer_timer = QTimer(self)
        self._footer_timer.setObjectName("telemetryFooterTimer")
        self._footer_timer.setInterval(500)
        self._footer_timer.timeout.connect(self._update_telemetry_footer)
        self._footer_timer.start()
        self._restore_geometry()
        self._update_mode()
        self._update_workspace(self.state.workspace)
        self._update_provenance()
        self._update_timeline_controls()
        self._update_freshness()
        self._populate_header_locations()
        self._update_telemetry_footer()
        self._ai_visible = True
        self.ai_pane.setVisible(True)
        self.ai_btn.setChecked(True)
        self._setup_tray()
        self._update_tray_tooltip()
        self._start_polling()
        # Start loading after the first paint so the window opens at once.
        QTimer.singleShot(60, self.state.start)
        QTimer.singleShot(320, self._maybe_first_run)

    # ---- construction -------------------------------------------------
    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("appRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- command header bar ----
        self.top_bar = QWidget()
        self.top_bar.setObjectName("commandHeader")
        self.top_bar.setFixedHeight(64)
        tb = QHBoxLayout(self.top_bar)
        tb.setContentsMargins(12, 7, 10, 7)
        tb.setSpacing(6)
        tb.addWidget(BrandMark(38), 0, Qt.AlignVCenter)
        brand_block = QWidget()
        brand_block.setObjectName("brandBlock")
        brand_block.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        brand_col = QVBoxLayout(brand_block)
        brand_col.setContentsMargins(0, 0, 0, 0)
        brand_col.setSpacing(2)
        brand_row = QHBoxLayout()
        brand_row.setSpacing(6)
        brand = QLabel("MIST WEATHER")
        brand.setObjectName("brand")
        brand.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        brand_row.addWidget(brand)
        self.version_pill = Pill(f"v{__version__}", "teal")
        self.version_pill.setObjectName("versionPill")
        self.version_pill.setToolTip("MIST Weather — Atmospheric Workstation")
        brand_row.addWidget(self.version_pill)
        brand_row.addStretch(1)
        brand_col.addLayout(brand_row)
        brand_sub_row = QHBoxLayout()
        brand_sub_row.setSpacing(6)
        self.mode_pill = Pill("LOADING", "muted")
        self.mode_pill.setObjectName("headerModePill")
        self.mode_pill.setToolTip("Data mode. LIVE, REPLAY, cached and unavailable states are never mixed silently.")
        brand_sub_row.addWidget(self.mode_pill)
        brand_sub_row.addStretch(1)
        brand_col.addLayout(brand_sub_row)
        tb.addWidget(brand_block)
        sep = QFrame()
        sep.setFixedWidth(1)
        sep.setFixedHeight(36)
        sep.setStyleSheet(f"background: {BORDER_HAIRLINE};")
        tb.addWidget(sep)

        # Rich location switcher: CITY, ST (RADAR_ID) · lat, lon + feed status line.
        loc_wrap = QWidget()
        loc_wrap.setObjectName("locationBlock")
        loc_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        lw = QVBoxLayout(loc_wrap)
        lw.setContentsMargins(0, 0, 0, 0)
        lw.setSpacing(1)
        loc_row = QHBoxLayout()
        loc_row.setSpacing(6)
        self.location_combo = QComboBox()
        self.location_combo.setObjectName("savedLocationSwitcher")
        self.location_combo.setMinimumWidth(240)
        self.location_combo.setMaximumWidth(300)
        self.location_combo.setFixedHeight(28)
        self.location_combo.setToolTip("Switch between saved locations")
        self.location_combo.setAccessibleName("Saved location switcher")
        self.location_combo.currentIndexChanged.connect(self._on_header_location_changed)
        loc_row.addWidget(self.location_combo)
        self.watchlist_btn = QPushButton("Watch List")
        self.watchlist_btn.setObjectName("watchListButton")
        self.watchlist_btn.setProperty("role", "ghost")
        self.watchlist_btn.setFixedHeight(28)
        self.watchlist_btn.setToolTip("Compare saved locations side by side")
        self.watchlist_btn.clicked.connect(self.open_watch_list)
        loc_row.addWidget(self.watchlist_btn)
        self.locations_btn = QPushButton("Manage")
        self.locations_btn.setObjectName("locationsButton")
        self.locations_btn.setProperty("role", "ghost")
        self.locations_btn.setFixedHeight(28)
        self.locations_btn.setToolTip("Search for a place and manage saved locations")
        self.locations_btn.clicked.connect(self.open_locations)
        loc_row.addWidget(self.locations_btn)
        lw.addLayout(loc_row)
        status_row = QHBoxLayout()
        status_row.setContentsMargins(2, 0, 0, 0)
        status_row.setSpacing(4)
        self.location_dot = QLabel("●")
        self.location_dot.setStyleSheet(f"color: {LIVE_GREEN}; font-size: 9px;")
        self.location_dot.setToolTip("Feed status indicator")
        status_row.addWidget(self.location_dot)
        self.location_status_label = QLabel("LIVE · NEXRAD LEVEL II ACTIVE")
        self.location_status_label.setObjectName("small")
        self.location_status_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")
        status_row.addWidget(self.location_status_label)
        status_row.addStretch(1)
        lw.addLayout(status_row)
        tb.addWidget(loc_wrap)

        self.updated_label = QLabel("Updated\n—")
        self.updated_label.setObjectName("telemetry")
        self.updated_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.updated_label.setToolTip("Local time of the latest observation or fetch for the active location.")
        tb.addWidget(self.updated_label)
        tb.addStretch(1)

        self.severe_status_label = QLabel("SPC — · CELL — · RADAR —")
        self.severe_status_label.setObjectName("severeStatusBadge")
        self.severe_status_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px; font-weight: 600;")
        self.severe_status_label.setToolTip("Severe status: SPC Day 1 risk · nearest tracked cell ETA · live radar feed age")
        tb.addWidget(self.severe_status_label)

        self.network_label = QLabel("● ONLINE")
        self.network_label.setObjectName("networkStatus")
        self.network_label.setToolTip("Network and live feed status")
        tb.addWidget(self.network_label)

        self.refresh_btn = QPushButton("REFRESH NOW")
        self.refresh_btn.setObjectName("headerRefreshButton")
        self.refresh_btn.setProperty("role", "primary")
        self.refresh_btn.setFixedHeight(30)
        self.refresh_btn.setToolTip("Refresh weather for the selected place (Ctrl+R / F5)")
        self.refresh_btn.clicked.connect(self.state.refresh)
        tb.addWidget(self.refresh_btn)
        self.offline_btn = QPushButton("Offline")
        self.offline_btn.setProperty("role", "toggle")
        self.offline_btn.setCheckable(True)
        self.offline_btn.setFixedHeight(28)
        self.offline_btn.setToolTip("Offline mode: cached weather only, storm replay always works (Ctrl+Shift+O)")
        self.offline_btn.toggled.connect(self._on_offline_toggled)
        tb.addWidget(self.offline_btn)
        self.ai_btn = QPushButton("AI Desk")
        self.ai_btn.setProperty("role", "toggle")
        self.ai_btn.setCheckable(True)
        self.ai_btn.setChecked(True)
        self.ai_btn.setFixedHeight(28)
        self.ai_btn.setToolTip("Show or hide the AI Weather Desk rail (Ctrl+Shift+A)")
        self.ai_btn.toggled.connect(self._set_ai_visible)
        tb.addWidget(self.ai_btn)
        self.present_btn = QPushButton("Present")
        self.present_btn.setProperty("role", "ghost")
        self.present_btn.setFixedHeight(28)
        self.present_btn.setToolTip("Presentation view: hide controls, keep mode and provenance (F11)")
        self.present_btn.clicked.connect(lambda: self.state.set_presentation(not self.state.presentation))
        tb.addWidget(self.present_btn)
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setObjectName("settingsButton")
        self.settings_btn.setProperty("role", "ghost")
        self.settings_btn.setFixedHeight(28)
        self.settings_btn.setToolTip("Units, polling intervals, AI endpoint, notifications and tray")
        self.settings_btn.clicked.connect(self.open_settings)
        tb.addWidget(self.settings_btn)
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

        # ---- secondary icon navigation bar ----
        self.nav_bar = QWidget()
        self.nav_bar.setObjectName("navBar")
        self.nav_bar.setFixedHeight(42)
        nb = QHBoxLayout(self.nav_bar)
        nb.setContentsMargins(14, 4, 12, 4)
        nb.setSpacing(4)
        self.nav_buttons: dict[str, NavTabButton] = {}
        for key, label, tip in (
            ("today", "TODAY", "Current conditions, forecast and official alerts (Ctrl+1)"),
            ("radar", "RADAR ROOM", "2D radar map and shared timeline (Ctrl+2)"),
            ("storm", "STORM LAB (3D)", "3D volumetric storm, lightning and vertical slice (Ctrl+3)"),
            ("ai", "AI WEATHER DESK", "Focus the Mist AI Weather Desk rail (Ctrl+4)"),
            ("replays", "HISTORICAL REPLAYS", "Shared historical replay timeline and bundled scenes (Ctrl+5)"),
            ("settings", "SETTINGS", "Units, polling intervals, AI endpoint, notifications and tray (Ctrl+,)"),
        ):
            b = NavTabButton(key, label)
            b.setToolTip(tip)
            b.setAccessibleName(label)
            b.clicked.connect(lambda _=False, k=key: self._on_nav_clicked(k))
            self.nav_buttons[key] = b
            nb.addWidget(b)
        nb.addStretch(1)
        self.nav_hint = QLabel("")
        self.nav_hint.setObjectName("small")
        self.nav_hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        nb.addWidget(self.nav_hint)
        outer.addWidget(self.nav_bar)

        # ---- 3-pane workstation: telemetry rail | workspace | AI desk ----
        self.content_row = QWidget()
        self.content_row.setObjectName("workspaceArea")
        cr = QVBoxLayout(self.content_row)
        cr.setContentsMargins(0, 0, 0, 0)
        cr.setSpacing(0)
        self.workstation_splitter = QSplitter(Qt.Horizontal)
        self.workstation_splitter.setObjectName("workstationSplitter")
        self.workstation_splitter.setChildrenCollapsible(False)
        self.workstation_splitter.setHandleWidth(3)

        self.telemetry_rail_scroll = QScrollArea()
        self.telemetry_rail_scroll.setObjectName("telemetryRailScroll")
        self.telemetry_rail_scroll.setWidgetResizable(True)
        self.telemetry_rail_scroll.setFrameShape(QFrame.NoFrame)
        self.telemetry_rail_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.telemetry_rail_scroll.setMinimumWidth(240)
        self.telemetry_rail_scroll.setMaximumWidth(380)
        self.telemetry_rail = self._build_telemetry_rail()
        self.telemetry_rail_scroll.setWidget(self.telemetry_rail)
        self.workstation_splitter.addWidget(self.telemetry_rail_scroll)

        self.stack = QStackedWidget()
        self.stack.setMinimumSize(0, 0)
        self.today = TodayWorkspace(self.state)
        self.radar = RadarRoomWorkspace(self.state)
        self.storm = StormLabWorkspace(self.state)
        self._wire_tactical_streams()
        try:
            self.radar.openCellInStormLab.connect(self._open_cell_in_storm_lab)
        except Exception:
            pass
        # Allow the center pane to shrink inside the 3-pane splitter on 1280x720.
        self.today.setMinimumWidth(360)
        for ws in (self.radar, self.storm):
            ws.setMinimumSize(0, 0)
            ws.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.stack.addWidget(self.today)
        self.stack.addWidget(self.radar)
        self.stack.addWidget(self.storm)
        self.workstation_splitter.addWidget(self.stack)

        self.ai_pane = AIPane(self.state)
        self.ai_pane.setMinimumWidth(280)
        self.ai_pane.setMaximumWidth(460)
        self.workstation_splitter.addWidget(self.ai_pane)
        self.workstation_splitter.setStretchFactor(0, 0)
        self.workstation_splitter.setStretchFactor(1, 1)
        self.workstation_splitter.setStretchFactor(2, 0)
        self.workstation_splitter.setSizes([300, 900, 340])
        self._splitter_user_moved = False
        self.workstation_splitter.splitterMoved.connect(self._on_splitter_moved)
        cr.addWidget(self.workstation_splitter)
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
        self.timeline_title = QLabel("HISTORICAL REPLAY")
        self.timeline_title.setStyleSheet(f"color: {AMBER}; font-size: 12px; font-weight: 750; letter-spacing: 1px;")
        tc.addWidget(self.timeline_title)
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

        # ---- 24px micro-telemetry footer strip ----
        self.telemetry_footer = QWidget()
        self.telemetry_footer.setObjectName("telemetryFooter")
        self.telemetry_footer.setFixedHeight(24)
        ff = QHBoxLayout(self.telemetry_footer)
        ff.setContentsMargins(14, 0, 12, 0)
        ff.setSpacing(18)
        self.footer_stream = QLabel("STREAM  —")
        self.footer_radar = QLabel("RADAR  —")
        self.footer_cells = QLabel("CELLS  0")
        self.footer_lightning = QLabel("LIGHTNING  0")
        self.footer_renderer = QLabel("RENDERER  —")
        for lbl in (self.footer_stream, self.footer_radar, self.footer_cells,
                    self.footer_lightning, self.footer_renderer):
            lbl.setObjectName("telemetry")
            lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")
            ff.addWidget(lbl)
        ff.addStretch(1)
        self.freshness_label = QLabel("")
        self.freshness_label.setObjectName("telemetry")
        self.freshness_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        self.freshness_label.setToolTip("Independent freshness of forecast, observation and alert feeds")
        ff.addWidget(self.freshness_label)
        outer.addWidget(self.telemetry_footer)

        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().setFixedHeight(22)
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
        bind("Ctrl+4", lambda: self._on_nav_clicked("ai"))
        bind("Ctrl+5", lambda: self._on_nav_clicked("replays"))
        bind("Ctrl+R", self.state.refresh)
        bind("F5", self.state.refresh)
        bind("F11", lambda: self.state.set_presentation(not self.state.presentation))
        bind("Esc", lambda: self.state.set_presentation(False))
        bind("Ctrl+Shift+A", lambda: self._set_ai_visible(not self._ai_visible))
        bind("Ctrl+Shift+O", lambda: self.offline_btn.toggle())
        bind("Ctrl+L", self.open_locations)
        bind("Ctrl+,", self.open_settings)

    # ---- wiring -------------------------------------------------------
    def _wire(self) -> None:
        s = self.state
        s.workspaceChanged.connect(self._update_workspace)
        s.presentationChanged.connect(self._apply_presentation)
        s.snapshotChanged.connect(self._update_mode)
        s.snapshotChanged.connect(self._update_provenance)
        s.snapshotChanged.connect(self._update_freshness)
        s.snapshotChanged.connect(self._update_tray_tooltip)
        s.snapshotChanged.connect(self._populate_header_locations)
        s.snapshotChanged.connect(self._update_location_header)
        s.snapshotChanged.connect(self._update_telemetry_footer)
        s.supplementalChanged.connect(self._update_location_header)
        s.alertsChanged.connect(self._update_telemetry_footer)
        s.cursorChanged.connect(self._update_telemetry_footer)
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
        self.today.locationSearchRequested.connect(self.open_locations)
        self.offline_btn.blockSignals(True)
        self.offline_btn.setChecked(bool(getattr(self.state, "offline", False)))
        self.offline_btn.blockSignals(False)

        # Optional state signals present in the full live upgrade, guarded for isolated tests.
        for sig_name, slot in (
            ("alertsChanged", self._update_freshness),
            ("alertsChanged", self._update_tray_tooltip),
            ("locationsChanged", self._populate_header_locations),
            ("locationsChanged", self._update_location_header),
            ("locationsChanged", self._update_telemetry_footer),
            ("configChanged", self._populate_header_locations),
            ("configChanged", self._on_config_changed),
            ("appModeChanged", self._on_app_mode_changed),
            ("alertNotification", self._on_alert_notification),
            ("forecastNotification", self._on_forecast_notification),
            ("pollingStatus", lambda msg: self._show_poll_status(str(msg))),
            ("liveRadarChanged", self._update_telemetry_footer),
            ("liveVolumeChanged", self._update_telemetry_footer),
            ("spcChanged", self._update_severe_badges),
            ("lightningChanged", self._update_severe_badges),
            ("stormCellsChanged", self._update_severe_badges),
            ("watchImpactsChanged", self._update_severe_badges),
            ("alertsChanged", self._update_severe_badges),
        ):
            sig = getattr(s, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(slot)
                except Exception:
                    pass

    def _show_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)

    def _on_weather_busy(self, busy: bool) -> None:
        # A new location starts a fresh desk conversation; old answers name the old place.
        # Routine refreshes/polls for the same location keep the conversation.
        current_id = getattr(getattr(self.state, "place", None), "id", "")
        if busy and current_id != self._ai_place_id:
            self._ai_place_id = current_id
            self.ai_pane.clear_conversation()
        self._update_freshness()
        self._update_mode()

    # ---- header / mode ------------------------------------------------
    def _update_mode(self) -> None:
        label = self.state.mode_label()
        if self.state.snapshot is None and self.state.weather_loading:
            label, tone = "LOADING", "muted"
        else:
            tone = {
                "LIVE": "live", "CACHED": "amber", "SAMPLE DATA": "amber",
                "REPLAY MODE": "amber", "REPLAY": "amber",
                "ERROR": "red", "NO DATA": "muted", "LOADING": "muted",
            }.get(label, "muted")
        if self.state.offline and label not in {"LOADING", "SAMPLE DATA", "REPLAY MODE"}:
            label = f"{label} · OFFLINE"
        self.mode_pill.set_state(label, tone)
        self._update_location_header()
        self._update_provenance()

    def _on_offline_changed(self, offline: bool) -> None:
        self.offline_btn.blockSignals(True)
        self.offline_btn.setChecked(offline)
        self.offline_btn.setText("Offline: ON" if offline else "Offline")
        self.offline_btn.blockSignals(False)
        self._update_mode()
        self._update_freshness()
        self._update_location_header()
        self._update_telemetry_footer()
        self._apply_polling_for_mode()

    def _on_offline_toggled(self, checked: bool) -> None:
        self.offline_btn.setText("Offline: ON" if checked else "Offline")
        self.state.set_offline(checked)

    def _on_app_mode_changed(self, mode) -> None:
        self._update_mode()
        self._update_freshness()
        self._populate_header_locations()
        self._update_location_header()
        self._update_telemetry_footer()
        self._apply_polling_for_mode()
        self._update_tray_tooltip()

    def _on_config_changed(self) -> None:
        self._update_polling_intervals()
        self._refresh_tray_visibility()
        self._update_freshness()
        self._update_location_header()
        self._update_telemetry_footer()
        self._update_tray_tooltip()

    def _current_mode(self) -> str:
        mode = getattr(self.state, "app_mode", None)
        if mode is None:
            snap = getattr(self.state, "snapshot", None)
            if snap is not None and getattr(snap, "mode", "") == "sample":
                return "replay"
            return "live"
        return _mode_value(mode)

    def _update_provenance(self) -> None:
        line = self.state.provenance_line()
        snap = getattr(self.state, "snapshot", None)
        if snap is not None and getattr(snap.location, "sample", False) and "SAMPLE" not in line.upper():
            line = line.replace("REPLAY MODE", "REPLAY MODE · SAMPLE DATA")
            if "SAMPLE" not in line.upper():
                line += " · SAMPLE DATA"
        self.presentation_label.setText("  ·  ".join(
            [APP_NAME, line.replace("MIST · ", "", 1), "Sources: NOAA NWS / Open-Meteo / NOAA NEXRAD"]
        ))

    def _update_freshness(self) -> None:
        if self.freshness_label is None:
            return
        if getattr(self.state, "weather_loading", False) and getattr(self.state, "snapshot", None) is None:
            self.freshness_label.setText("Forecast — · Obs — · Alerts —")
            return
        snap = getattr(self.state, "snapshot", None)
        alerts = getattr(self.state, "alerts", None)
        now = utcnow()
        parts = []
        if snap is not None:
            fs = snap.forecast_status
            age = format_age(fs.fetched_at, now) if getattr(fs, "fetched_at", None) else "—"
            parts.append(f"Fcst {fs.state} {age}")
            os_ = snap.observation_status
            oage = format_age(os_.fetched_at, now) if getattr(os_, "fetched_at", None) else "—"
            parts.append(f"Obs {os_.state} {oage}")
        else:
            parts.extend(["Fcst —", "Obs —"])
        if alerts is not None:
            parts.append(f"Alerts {alerts.state}")
        else:
            parts.append("Alerts —")
        if self.state.offline:
            parts.append("OFFLINE")
        self.freshness_label.setText(" · ".join(parts))
        self.freshness_label.setToolTip(
            "Feed freshness is independent: " + " | ".join(parts)
        )

    # ---- header saved-location switcher --------------------------------
    def _header_locations(self) -> list:
        return location_entries(self.state)

    def _populate_header_locations(self) -> None:
        combo = getattr(self, "location_combo", None)
        if combo is None:
            return
        self._syncing_location = True
        combo.blockSignals(True)
        try:
            populate_location_combo(combo, self.state)
            for i in range(combo.count()):
                lid = combo.itemData(i)
                loc = self._locate_entry(lid) if lid else None
                if loc is not None:
                    combo.setItemText(i, _header_location_text(loc, self.state))
        finally:
            combo.blockSignals(False)
            self._syncing_location = False
        self._update_location_header()

    def _locate_entry(self, location_id: str):
        for loc in self._header_locations():
            if getattr(loc, "id", "") == location_id:
                return loc
        return None

    def _on_header_location_changed(self, index: int) -> None:
        if self._syncing_location or index < 0:
            return
        lid = self.location_combo.itemData(index)
        if not lid or lid == getattr(getattr(self.state, "place", None), "id", ""):
            return
        select_state_location(self.state, lid)

    def _update_location_header(self) -> None:
        """Refresh the header feed-status line, network dot and Updated stamp."""
        place = getattr(self.state, "place", None)
        snap = getattr(self.state, "snapshot", None)
        offline = bool(getattr(self.state, "offline", False))
        loading = bool(getattr(self.state, "weather_loading", False))
        mode = self._current_mode()
        if offline:
            status, color = "OFFLINE · CACHED DATA ONLY", SEVERE_AMBER
        elif loading and snap is None:
            status, color = "LOADING · CONNECTING TO FEEDS", TEXT_MUTED
        elif mode == "replay" or getattr(place, "sample", False):
            status, color = "REPLAY · SAMPLE DATA", SEVERE_AMBER
        else:
            status, color = "LIVE · NEXRAD LEVEL II ACTIVE", LIVE_GREEN
        label = getattr(self, "location_status_label", None)
        if label is not None:
            label.setText(status)
            label.setStyleSheet(f"color: {TEXT_SECONDARY if color == LIVE_GREEN else color}; font-size: 10px;")
        dot = getattr(self, "location_dot", None)
        if dot is not None:
            dot.setStyleSheet(f"color: {color}; font-size: 9px;")
        net = getattr(self, "network_label", None)
        if net is not None:
            net.setText("● OFFLINE" if offline else "● ONLINE")
            net.setStyleSheet(
                f"color: {SEVERE_AMBER if offline else LIVE_GREEN}; font-size: 10px; font-weight: 700; letter-spacing: 0.5px;"
            )
        updated = getattr(self, "updated_label", None)
        if updated is not None:
            tz = (getattr(snap, "timezone", None) if snap is not None else None) \
                or getattr(place, "timezone", None)
            ts = None
            if snap is not None:
                cur = getattr(snap, "current", None)
                ts = getattr(cur, "timestamp", None) if cur is not None else None
                if ts is None:
                    obs = getattr(snap, "observation_status", None)
                    ts = getattr(obs, "fetched_at", None) or getattr(snap, "fetched_at", None)
            if ts is not None:
                local = to_local(ts, tz)
                txt = local.strftime("%I:%M %p %Z").lstrip("0") if local is not None else "—"
                updated.setText(f"Updated\n{txt}")
            else:
                updated.setText("Updated\n—")

    # ---- responsive workstation layout --------------------------------
    def _on_splitter_moved(self, *_args) -> None:
        self._splitter_user_moved = True

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_responsive_layout()

    def _apply_responsive_layout(self) -> None:
        """Keep the three-pane workstation readable on 1280x720 and 1080p screens."""
        w = int(self.width())
        h = int(self.height())
        if w <= 0 or h <= 0:
            return
        compact = w < 1440
        dock = getattr(self, "timeline_dock", None)
        if dock is not None:
            show_dock = h >= 780
            if dock.isHidden() == show_dock:
                dock.setVisible(show_dock)
        split = getattr(self, "workstation_splitter", None)
        ai = getattr(self, "ai_pane", None)
        if split is None or ai is None or getattr(self.state, "presentation", False):
            return
        if getattr(self, "_splitter_user_moved", False):
            return
        sizes = split.sizes()
        if len(sizes) != 3 or ai.isHidden():
            return
        target_l, target_r = (262, 306) if compact else (300, 340)
        if abs(sizes[0] - target_l) > 4 or abs(sizes[2] - target_r) > 4:
            center = max(320, w - target_l - target_r - 6)
            split.setSizes([target_l, center, target_r])

    # ---- severe-tactical stream wiring ---------------------------------
    def _open_cell_in_storm_lab(self, cell) -> None:
        """Jump from Radar Room cell detail to Storm Lab with the cell in view."""
        try:
            cells = list(getattr(self.state, "storm_cells", []) or [])
            setter = getattr(self.storm, "set_storm_cells", None)
            if callable(setter):
                setter(cells)
            focus = getattr(self.storm, "focus_cell", None)
            if callable(focus):
                focus(cell)
            self.state.set_workspace("storm")
        except Exception:
            pass

    def _wire_tactical_streams(self) -> None:
        """Connect shared lightning/cell/SPC state to every workspace and the rail."""
        for sig_name in ("stormCellsChanged", "lightningChanged", "spcChanged"):
            sig = getattr(self.state, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(self._sync_tactical_views)
                except Exception:
                    pass
        self._sync_tactical_views()

    def _tactical_flashes(self) -> list:
        feed = getattr(self.state, "_lightning_feed", None)
        if feed is None:
            return []
        try:
            return list(feed.active_flashes() or [])
        except Exception:
            return []

    def _sync_tactical_views(self, *_args) -> None:
        if getattr(self, "_closed", False):
            return
        state = self.state
        cells = list(getattr(state, "storm_cells", []) or [])
        strikes = list(getattr(state, "lightning_strikes", []) or [])
        risk = getattr(state, "spc_location_risk", None) or getattr(state, "spc_risk", None)
        eta_tracks = [c for c in cells if getattr(c, "eta_minutes", None) is not None]
        approaching = (min(eta_tracks, key=lambda c: float(getattr(c, "eta_minutes", 0) or 0))
                       if eta_tracks else (cells[0] if cells else None))
        for view in (getattr(self, "today", None), getattr(self, "telemetry_rail", None)):
            if view is None:
                continue
            for setter, value in (("set_spc_risk", risk), ("set_approaching_cell", approaching)):
                fn = getattr(view, setter, None)
                if callable(fn):
                    try:
                        fn(value)
                    except Exception:
                        pass
        storm = getattr(self, "storm", None)
        if storm is not None and hasattr(storm, "apply_state_tactical"):
            try:
                storm.apply_state_tactical(cells, strikes, self._tactical_flashes())
            except Exception:
                pass
        radar = getattr(self, "radar", None)
        if radar is not None:
            for setter, value in (("set_storm_cells", cells), ("set_lightning_strikes", strikes)):
                fn = getattr(radar, setter, None)
                if callable(fn):
                    try:
                        fn(value)
                    except Exception:
                        pass
        if getattr(self, "telemetry_footer", None) is not None:
            self._update_telemetry_footer()

    # ---- workstation chrome ---------------------------------------------
    def _build_telemetry_rail(self):
        """Use a compact Today rail when the Today module provides one, else built-in rail."""
        try:
            import inspect
            params = inspect.signature(TodayWorkspace.__init__).parameters
            for kw in ("compact", "rail_mode", "compact_mode"):
                if kw in params:
                    rail = TodayWorkspace(self.state, **{kw: True})
                    try:
                        rail.locationSearchRequested.connect(self.open_locations)
                    except Exception:
                        pass
                    return rail
        except Exception:
            pass
        return TelemetryRail(self.state)

    def _refresh_nav_active(self) -> None:
        for key, btn in getattr(self, "nav_buttons", {}).items():
            try:
                btn.set_active(key == self._active_nav_key)
            except Exception:
                pass
        hint = getattr(self, "nav_hint", None)
        if hint is not None:
            if self._active_nav_key == "replays":
                hint.setText("HISTORICAL REPLAY TIMELINE ACTIVE")
            elif self._active_nav_key == "ai":
                hint.setText("AI WEATHER DESK FOCUSED")
            else:
                hint.setText("")

    def _on_nav_clicked(self, key: str) -> None:
        if key in {"today", "radar", "storm"}:
            self._active_nav_key = key
            self.state.set_workspace(key)
            self._refresh_nav_active()
        elif key == "replays":
            self._active_nav_key = "replays"
            self.state.set_workspace("radar")
            self._refresh_nav_active()
            try:
                self.timeline_bar.setFocus(Qt.OtherFocusReason)
            except Exception:
                pass
            self.statusBar().showMessage(
                "Historical replay timeline — bundled KTLX scenes; use Play and the shared scrubber.", 6000
            )
        elif key == "ai":
            self._active_nav_key = "ai"
            self._set_ai_visible(True)
            self._refresh_nav_active()
            focus_fn = getattr(self.ai_pane, "focus_input", None)
            if callable(focus_fn):
                try:
                    focus_fn()
                except Exception:
                    pass
            else:
                edit = getattr(self.ai_pane, "input", None) or getattr(self.ai_pane, "question_edit", None)
                if edit is not None and hasattr(edit, "setFocus"):
                    try:
                        edit.setFocus(Qt.OtherFocusReason)
                    except Exception:
                        pass
        elif key == "settings":
            self.open_settings()

    def _update_severe_badges(self) -> None:
        """Refresh compact severe-status badge text in the top bar."""
        try:
            from .severe_status import severe_status_text
            text = severe_status_text(self.state)
        except Exception:
            text = "SPC — · CELL — · RADAR —"
        label = getattr(self, "severe_status_label", None)
        if label is not None:
            label.setText(text)
            label.setToolTip("Severe status: " + text)

    def _update_telemetry_footer(self) -> None:
        """Refresh the 24px monospace telemetry strip (stream, radar, cells, lightning, renderer)."""
        self._update_severe_badges()
        try:
            label = self.state.mode_label()
        except Exception:
            label = "NO DATA"
        stream = "LIVE STREAM" if label == "LIVE" and not getattr(self.state, "offline", False) else label
        try:
            self.footer_stream.setText(f"STREAM  {stream}")
        except Exception:
            pass
        station, vcp, sweeps = self._footer_radar_info()
        try:
            if station:
                vcp_txt = f"VCP-{int(vcp):03d}" if isinstance(vcp, (int, float)) and vcp else "VCP-—"
                self.footer_radar.setText(f"RADAR  {station} · {vcp_txt} · {sweeps} SWEEPS")
            else:
                self.footer_radar.setText("RADAR  —")
        except Exception:
            pass
        hosts = (getattr(self, "storm", None), getattr(self, "radar", None))
        cells = _cell_tracks(self.state, hosts)
        strikes = _lightning_strikes(self.state, hosts)
        try:
            self.footer_cells.setText(f"CELLS  {len(cells)}")
            self.footer_lightning.setText(f"LIGHTNING  {len(strikes)}")
        except Exception:
            pass
        renderer, fps = self._footer_render_info()
        try:
            txt = f"RENDERER  {renderer}"
            if fps and fps > 0.2:
                txt += f" · {fps:.0f} FPS"
            self.footer_renderer.setText(txt)
        except Exception:
            pass

    def _footer_radar_info(self) -> tuple[str, int | None, int]:
        """Active radar station, VCP and sweep count (live volume first, else replay scan)."""
        lv = getattr(self.state, "live_volume", None)
        if lv is not None:
            try:
                vol = getattr(lv, "volume", lv)
                scan = getattr(lv, "scan", None) or getattr(vol, "scan", None)
                station = str(getattr(lv, "station_id", "") or getattr(scan, "station", "") or "")
                vcp = getattr(lv, "vcp", None) or getattr(scan, "vcp", None)
                sweeps = getattr(lv, "sweeps", None) or getattr(scan, "sweeps", None) or []
                if station:
                    return station, vcp if isinstance(vcp, int) else None, len(list(sweeps))
            except Exception:
                pass
        try:
            storm = getattr(self, "storm", None)
            active = storm._active_view() if storm is not None else None
            vol = active.volume() if active is not None and hasattr(active, "volume") else None
            if vol is None:
                vol = self.state.frame_volume()
            scan = getattr(vol, "scan", None) if vol is not None else None
            if scan is not None:
                station = str(getattr(scan, "station", "") or "")
                vcp = getattr(scan, "vcp", None)
                sweeps = getattr(scan, "sweeps", None) or []
                if station:
                    return station, vcp if isinstance(vcp, int) else None, len(list(sweeps))
        except Exception:
            pass
        return "", None, 0

    def _footer_render_info(self) -> tuple[str, float]:
        storm = getattr(self, "storm", None)
        if storm is None:
            return "SOFTWARE FALLBACK", 0.0
        try:
            info = storm.telemetry()
            active = storm._active_view()
            gl_widget = getattr(storm, "gl_widget", None)
            fps = float(info.get("fps") or 0.0)
            if gl_widget is not None and active is gl_widget and bool(info.get("is_gpu")):
                return "VOLUMETRIC GL", fps
            renderer = str(info.get("renderer") or info.get("adapter") or "")
            if gl_widget is not None and active is gl_widget and "OpenGL" in renderer:
                return "VOLUMETRIC GL", fps
            return "SOFTWARE FALLBACK", fps
        except Exception:
            return "SOFTWARE FALLBACK", 0.0

    # ---- dialogs --------------------------------------------------------
    def open_locations(self) -> LocationDialog:
        dialog = LocationDialog(self.state, self)
        self._location_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def open_watch_list(self):
        from .watch_list import WatchListDialog
        dialog = WatchListDialog(self.state, self)
        self._watch_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _apply_current_theme(self) -> None:
        cfg = getattr(self.state, "config", None)
        name = str(getattr(cfg, "theme", "obsidian") or "obsidian") if cfg is not None else "obsidian"
        try:
            from PySide6.QtWidgets import QApplication
            from .theme import apply_theme
            app = QApplication.instance()
            if app is not None:
                apply_theme(app, name)
        except Exception:
            pass

    def open_settings(self) -> SettingsDialog:
        cfg = getattr(self.state, "config", None)
        dialog = SettingsDialog(cfg, self)
        self._settings_dialog = dialog
        if dialog.exec() == QDialog.Accepted:
            self._apply_settings(dialog.values())
        return dialog

    def _apply_settings(self, values: dict) -> None:
        for poll_key in ("poll_alerts_seconds", "poll_radar_seconds", "poll_forecast_seconds"):
            if poll_key in values:
                try:
                    self._runtime_poll[poll_key] = int(values[poll_key])
                except Exception:
                    pass
        cfg = getattr(self.state, "config", None)
        if cfg is not None:
            for key, value in values.items():
                try:
                    setattr(cfg, key, value)
                except Exception:
                    pass
            _safe_save_config(cfg)
        self._apply_current_theme()
        signals = getattr(self.state, "settingsChanged", None)
        if signals is not None:
            try:
                signals.emit()
            except Exception:
                pass
        else:
            setter = getattr(self.state, "set_setting", None)
            if callable(setter):
                for key, value in values.items():
                    try:
                        setter(key, value)
                    except Exception:
                        pass
        # AI configuration: prefer endpoint-aware API when available, keep 3-arg fallback.
        provider = normalize_ai_provider(values.get("ai_provider", "ollama"))
        base_url = str(values.get("ai_base_url", "") or "").strip()
        model = str(values.get("ai_model", "") or "").strip()
        enabled = bool(values.get("ai_enabled", False))
        timeout = float(values.get("ai_timeout", 30.0) or 30.0)
        endpoint_fn = getattr(self.state, "set_ai_endpoint", None)
        if callable(endpoint_fn):
            try:
                endpoint_fn(AIEndpointConfig(provider=provider, base_url=base_url, model=model, timeout=timeout))
                cfg_fn = getattr(self.state, "set_ai_config", None)
                if callable(cfg_fn):
                    try:
                        cfg_fn(enabled, provider, model, base_url)
                    except TypeError:
                        pass
            except Exception:
                pass
        else:
            setter = getattr(self.state, "set_ai_config", None)
            if callable(setter):
                try:
                    setter(enabled, provider, model, base_url)
                except TypeError:
                    try:
                        setter(enabled, provider, model)
                    except Exception:
                        pass
                except Exception:
                    pass
        # Persist AI fields if config is absent (base state tests).
        if cfg is None:
            cache = getattr(self.state, "cache", None)
            if cache is not None and hasattr(cache, "set_setting"):
                for key in ("ai_enabled", "ai_provider", "ai_base_url", "ai_model", "ai_timeout"):
                    try:
                        cache.set_setting(key, values[key])
                    except Exception:
                        pass
            for attr_name in ("ai_enabled", "ai_provider", "ai_base_url", "ai_model", "ai_timeout"):
                try:
                    if attr_name in values:
                        setattr(self.state, attr_name, values[attr_name])
                except Exception:
                    pass
        self._update_polling_intervals()
        self._apply_polling_for_mode()
        refresher = getattr(self.state, "refresh_saved_forecasts", None)
        if callable(refresher):
            try:
                refresher()
            except Exception:
                pass
        self._refresh_tray_visibility()
        self._update_mode()
        self._update_freshness()
        self._update_tray_tooltip()
        sig = getattr(self.state, "configChanged", None)
        if sig is not None and hasattr(sig, "emit"):
            try:
                sig.emit()
            except Exception:
                pass
        self.statusBar().showMessage("Settings saved.", 5000)

    def _maybe_first_run(self) -> None:
        if _truthy_env("MIST_DISABLE_DIALOGS"):
            return
        if getattr(self.state, "location_configured", True) is False:
            if getattr(self.state, "saved_locations", None) == [] or getattr(self.state, "config", None) is not None:
                self.open_locations()

    # ---- polling --------------------------------------------------------
    def _polling_allowed(self, kind: str) -> bool:
        if _truthy_env("MIST_DISABLE_POLLING"):
            return False
        if self._current_mode() == "replay":
            return False
        if getattr(self.state, "offline", False) and kind != "forecast":
            return False
        if kind == "forecast":
            return not bool(getattr(self.state, "offline", False))
        return True

    def _poll_alerts(self) -> None:
        if not self._polling_allowed("alerts"):
            return
        fn = getattr(self.state, "refresh_alerts", None)
        if callable(fn):
            self.last_poll_status = "Alerts refresh requested"
            self._show_poll_status(self.last_poll_status)
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self._show_poll_status(f"Alert refresh failed: {exc}")

    def _poll_radar(self) -> None:
        if not self._polling_allowed("radar"):
            return
        fn = getattr(self.state, "refresh_radar", None)
        if callable(fn):
            self.last_poll_status = "Radar refresh requested"
            self._show_poll_status(self.last_poll_status)
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self._show_poll_status(f"Radar refresh failed: {exc}")

    def _poll_forecast(self) -> None:
        if not self._polling_allowed("forecast"):
            return
        fn = getattr(self.state, "refresh", None)
        if callable(fn):
            if getattr(self.state, "weather_loading", False):
                return
            self.last_poll_status = "Forecast refresh requested"
            self._show_poll_status(self.last_poll_status)
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self._show_poll_status(f"Forecast refresh failed: {exc}")

    def _show_poll_status(self, message: str) -> None:
        self.last_poll_status = message
        self.statusBar().showMessage(message, 5000)

    def _polling_config(self) -> tuple[int, int, int]:
        cfg = getattr(self.state, "config", None)
        def val(name, default):
            raw = getattr(cfg, name, None) if cfg is not None else None
            if raw is None:
                raw = self._runtime_poll.get(name, default)
            try:
                return max(30_000, int(float(raw)) * 1000)
            except Exception:
                return default * 1000
        return val("poll_alerts_seconds", 120), val("poll_radar_seconds", 300), val("poll_forecast_seconds", 600)

    def _ensure_poll_timers(self) -> None:
        if getattr(self, "_alert_timer", None) is not None:
            return
        self._alert_timer = QTimer(self)
        self._alert_timer.setObjectName("alertPollTimer")
        self._alert_timer.timeout.connect(self._poll_alerts)
        self._radar_timer = QTimer(self)
        self._radar_timer.setObjectName("radarPollTimer")
        self._radar_timer.timeout.connect(self._poll_radar)
        self._forecast_timer = QTimer(self)
        self._forecast_timer.setObjectName("forecastPollTimer")
        self._forecast_timer.timeout.connect(self._poll_forecast)

    def _update_polling_intervals(self) -> None:
        self._ensure_poll_timers()
        a, r, f = self._polling_config()
        self._alert_timer.setInterval(a)
        self._radar_timer.setInterval(r)
        self._forecast_timer.setInterval(f)

    def _start_polling(self) -> None:
        self._ensure_poll_timers()
        self._update_polling_intervals()
        self._apply_polling_for_mode()

    def _apply_polling_for_mode(self) -> None:
        self._ensure_poll_timers()
        allowed = (self._current_mode() != "replay"
                   and not bool(getattr(self.state, "offline", False))
                   and not _truthy_env("MIST_DISABLE_POLLING"))
        for timer in (self._alert_timer, self._radar_timer, self._forecast_timer):
            if allowed:
                if not timer.isActive():
                    timer.start()
            else:
                timer.stop()

    def _stop_polling(self) -> None:
        for name in ("_alert_timer", "_radar_timer", "_forecast_timer"):
            timer = getattr(self, name, None)
            if timer is not None:
                timer.stop()

    # ---- tray -----------------------------------------------------------
    def _tray_allowed(self) -> bool:
        if _truthy_env("MIST_DISABLE_TRAY"):
            return False
        cfg = getattr(self.state, "config", None)
        if cfg is not None and getattr(cfg, "tray_enabled", True) is False:
            return False
        try:
            return bool(QSystemTrayIcon.isSystemTrayAvailable())
        except Exception:
            return False

    def _setup_tray(self) -> None:
        if not self._tray_allowed():
            self.tray_icon = None
            return
        tray = QSystemTrayIcon(QIcon(logo_pixmap(64)), self)
        tray.setToolTip(f"{APP_NAME} — {APP_LONG_NAME}")
        menu = QMenu(self)
        show_action = QAction("Show MIST", self)
        show_action.triggered.connect(self._restore_from_tray)
        refresh_action = QAction("Quick Refresh", self)
        refresh_action.triggered.connect(self.state.refresh)
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self._quit_from_tray)
        menu.addAction(show_action)
        menu.addAction(refresh_action)
        menu.addSeparator()
        menu.addAction(quit_action)
        self.tray_menu = menu
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self.tray_icon = tray

    def _refresh_tray_visibility(self) -> None:
        cfg = getattr(self.state, "config", None)
        enabled = True if cfg is None else bool(getattr(cfg, "tray_enabled", True))
        if self.tray_icon is None:
            if enabled and self._tray_allowed():
                self._setup_tray()
            return
        if enabled:
            self.tray_icon.show()
        else:
            self.tray_icon.hide()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self._apply_polling_for_mode()
        self.raise_()
        self.activateWindow()

    def _on_tray_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self._restore_from_tray()

    def _quit_from_tray(self) -> None:
        self._force_quit = True
        if self.tray_icon is not None:
            self.tray_icon.hide()
        self.close()

    def _update_tray_tooltip(self) -> None:
        if self.tray_icon is None:
            return
        snap = getattr(self.state, "snapshot", None)
        mode = self.state.mode_label()
        if snap is not None and snap.current is not None and snap.current.temperature_f is not None:
            temp = f"{snap.current.temperature_f:.0f}°F"
        else:
            temp = "No data"
        place = getattr(getattr(snap, "location", None), "label", None) or getattr(getattr(self.state, "place", None), "label", "")
        text = f" {place}" if place else ""
        cond = ""
        if snap is not None and getattr(snap, "current", None) is not None:
            cond = str(getattr(snap.current, "text_description", "") or "").strip()
        alert_txt = ""
        alerts = getattr(self.state, "alerts", None)
        try:
            current = list(alerts.current_alerts()) if alerts is not None else []
        except Exception:
            current = []
        if current:
            alert_txt = f" · {current[0].event}" + (f" (+{len(current) - 1})" if len(current) > 1 else "")
        cond_txt = f" · {cond}" if cond else ""
        self.tray_icon.setToolTip(f"{APP_NAME} · {temp}{cond_txt}{text} · {mode}{alert_txt}")

    # ---- alert notifications -------------------------------------------
    def _live_alerts_fresh(self) -> bool:
        if getattr(self.state, "offline", False):
            return False
        if self._current_mode() == "replay":
            return False
        if _mode_value(getattr(self.state, "app_mode", None)) == "replay":
            return False
        snap = getattr(self.state, "snapshot", None)
        if snap is None or getattr(snap, "mode", "") in {"sample", "replay"}:
            return False
        if getattr(snap.location, "sample", False):
            return False
        alerts = getattr(self.state, "alerts", None)
        if alerts is None or getattr(alerts, "state", "") != "active":
            return False
        prov = getattr(alerts, "provenance", None)
        if prov is not None and getattr(prov, "mode", "live") != "live":
            return False
        return True

    def _on_alert_notification(self, alert, kind: str) -> None:
        """React to state alert lifecycle signal; notify only for fresh live alerts."""
        from ..analysis.alerts import should_notify
        if not self._live_alerts_fresh():
            return
        cfg = getattr(self.state, "config", None)
        if not should_notify(alert, kind, cfg):
            return
        key = (getattr(alert, "id", ""), kind, getattr(alert, "expires", None), getattr(alert, "message_type", ""))
        if key in self._notified_alerts:
            return
        self._notified_alerts.add(key)
        self._emit_alert_notification(alert, kind)

    def _emit_alert_notification(self, alert, kind: str = "new") -> None:
        title = f"{APP_NAME} · {getattr(alert, 'event', 'Weather alert')}"
        headline = getattr(alert, "headline", "") or getattr(alert, "description", "") or "Official alert issued."
        body = " ".join(str(headline).split())
        area = getattr(alert, "area_desc", "")
        sender = getattr(alert, "sender_name", "")
        if sender:
            body += f" — {sender}"
        if area:
            body += f" · {area}"
        expires = getattr(alert, "expires", None) or getattr(alert, "ends", None)
        if expires is not None:
            body += f" · Expires {format_utc(expires, '%a %H:%M UTC')}"
        if kind == "upgraded":
            title += " (upgraded)"
        try:
            from ..analysis.alerts import warning_tag_for
            tag = warning_tag_for(alert)
            if getattr(tag, "label", ""):
                body += f" · {tag.label}"
                if tag.tornado_emergency or tag.severity_rank >= 150:
                    title += " — EMERGENCY"
        except Exception:
            pass
        self.last_notification = (title, body[:420])
        shown = False
        if self.tray_icon is not None and self.tray_icon.isVisible():
            try:
                self.tray_icon.showMessage(title, body[:420], QSystemTrayIcon.Warning, 8000)
                shown = True
            except Exception:
                shown = False
        if not shown and not _truthy_env("MIST_DISABLE_NOTIFY"):
            exe = shutil.which("notify-send")
            if exe:
                try:
                    subprocess.Popen(
                        [exe, "-a", APP_NAME, "-u", "critical", title, body[:420]],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                except Exception:
                    pass
        self.statusBar().showMessage(f"{title}: {body[:140]}", 9000)
        self._dispatch_alert_outbound(alert, kind)

    def _dispatch_alert_outbound(self, alert, kind: str) -> None:
        """Non-blocking outbound dispatch to configured webhook / ntfy / Hermes."""
        cfg = getattr(self.state, "config", None)
        if cfg is None or not bool(getattr(cfg, "dispatch_enabled", False)):
            return
        try:
            from ..analysis.alert_history import DispatchDeduper, dispatch_outbound_async
            if self._dispatch_deduper is None:
                cache = getattr(self.state, "cache", None)
                root = None
                if cache is not None and callable(getattr(cache, "cache_dir", None)):
                    try:
                        root = cache.cache_dir() / "alert_dispatch_state.json"
                    except Exception:
                        root = None
                self._dispatch_deduper = DispatchDeduper(
                    root, cooldown_seconds=float(getattr(cfg, "dispatch_cooldown_seconds", 900) or 900),
                )
            dispatch_outbound_async(
                alert, kind, cfg.dispatch_config(), self._dispatch_deduper,
                place=getattr(self.state, "place", None),
                callback=self._on_dispatch_done,
            )
        except Exception:
            pass

    def _on_dispatch_done(self, results) -> None:
        try:
            self.last_dispatch_results = list(results or [])
        except Exception:
            pass

    # ---- forecast-based notices (not official warnings) -----------------
    def _on_forecast_notification(self, notice, place_id: str = "") -> None:
        """React to state forecast notices; emit a desktop/tray notification."""
        if notice is None:
            return
        if _mode_value(getattr(self.state, "app_mode", None)) == "replay":
            return
        if getattr(self.state, "offline", False):
            return
        cfg = getattr(self.state, "config", None)
        if cfg is not None and not bool(getattr(cfg, "notify_forecast", True)):
            return
        key = str(getattr(notice, "key", "") or "")
        if not key:
            key = f"{getattr(notice, 'place_id', place_id)}:{getattr(notice, 'kind', '')}:{getattr(notice, 'headline', '')}"
        if key in self._notified_forecast:
            return
        self._notified_forecast.add(key)
        self._emit_forecast_notification(notice)

    def _emit_forecast_notification(self, notice) -> None:
        title = f"{APP_NAME} · Forecast notice"
        headline = " ".join(str(getattr(notice, "headline", "") or "Forecast change").split())
        detail = " ".join(str(getattr(notice, "detail", "") or "").split())
        body = headline
        if detail and detail not in body:
            body = f"{headline} — {detail}" if headline else detail
        if "not an official warning" not in body.lower():
            body += " Forecast notice, not an official warning."
        body = body[:420]
        self.last_notification = (title, body)
        shown = False
        if self.tray_icon is not None and self.tray_icon.isVisible():
            try:
                self.tray_icon.showMessage(title, body, QSystemTrayIcon.Information, 8000)
                shown = True
            except Exception:
                shown = False
        if not shown and not _truthy_env("MIST_DISABLE_NOTIFY"):
            exe = shutil.which("notify-send")
            if exe:
                try:
                    subprocess.Popen(
                        [exe, "-a", APP_NAME, "-u", "normal", title, body],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                except Exception:
                    pass
        self.statusBar().showMessage(f"{title}: {body[:140]}", 9000)

    # ---- window geometry -------------------------------------------------
    def _restore_geometry(self) -> None:
        cfg = getattr(self.state, "config", None)
        if cfg is None:
            return
        encoded = getattr(cfg, "window_geometry", "") or ""
        if encoded:
            try:
                if self.restoreGeometry(QByteArray.fromBase64(encoded.encode("ascii"))):
                    if getattr(cfg, "window_maximized", False):
                        self.showMaximized()
                    return
            except Exception:
                pass
        try:
            w = int(getattr(cfg, "window_width", 1500) or 1500)
            h = int(getattr(cfg, "window_height", 950) or 950)
            if 900 <= w <= 8000 and 600 <= h <= 5000:
                self.resize(w, h)
            x = int(getattr(cfg, "window_x", -1))
            y = int(getattr(cfg, "window_y", -1))
            if x >= 0 and y >= 0:
                self.move(x, y)
        except Exception:
            pass

    def _save_geometry(self) -> None:
        cfg = getattr(self.state, "config", None)
        if cfg is None or "PYTEST_CURRENT_TEST" in os.environ:
            return
        try:
            geo = bytes(self.saveGeometry().toBase64()).decode("ascii")
            cfg.window_geometry = geo
            cfg.window_width = int(self.width())
            cfg.window_height = int(self.height())
            cfg.window_x = int(self.x())
            cfg.window_y = int(self.y())
            cfg.window_maximized = bool(self.isMaximized())
            _safe_save_config(cfg)
        except Exception:
            pass

    # ---- workspaces ---------------------------------------------------
    def _update_workspace(self, name: str) -> None:
        idx = {"today": 0, "radar": 1, "storm": 2}.get(name, 0)
        self.stack.setCurrentIndex(idx)
        if name in {"today", "storm"}:
            self._active_nav_key = name
        elif name == "radar" and self._active_nav_key != "replays":
            self._active_nav_key = "radar"
        self._refresh_nav_active()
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
            if self._ai_visible:
                try:
                    sizes = self.workstation_splitter.sizes()
                    if len(sizes) == 3 and sizes[2] < 40:
                        total = max(1, sum(sizes))
                        target_r = 306 if self.width() < 1440 else 340
                        center = max(320, total - sizes[0] - target_r)
                        self.workstation_splitter.setSizes([sizes[0], center, target_r])
                except Exception:
                    pass
        self.ai_btn.blockSignals(True)
        self.ai_btn.setChecked(self._ai_visible)
        self.ai_btn.blockSignals(False)
        if not self._ai_visible and self._active_nav_key == "ai":
            self._active_nav_key = getattr(self.state, "workspace", "today") or "today"
            self._refresh_nav_active()

    def _apply_presentation(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self.top_bar.setVisible(not enabled)
        self.nav_bar.setVisible(not enabled)
        self.presentation_bar.setVisible(enabled)
        self.ai_pane.setVisible((not enabled) and self._ai_visible)
        self.telemetry_rail_scroll.setVisible(not enabled)
        self.timeline_controls.setVisible(not enabled)
        # Presentation keeps the instrument view, data inspector, timeline and
        # provenance, and hides control surfaces only.
        controls = getattr(self.storm, "controls", None)
        if controls is not None:
            controls.setVisible(not enabled)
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
            snap = getattr(self.state, "snapshot", None)
            live_mode = (self._current_mode() == "live" and snap is not None and not getattr(snap.location, "sample", False))
            if live_mode:
                self.frame_title.setText("Historical replay timeline — bundled KTLX scenes only; not live radar")
            else:
                self.frame_title.setText("KTLX super-resolution reflectivity · dBZ · same cursor in Radar Room and Storm Lab")
            self.frame_stamp.set_state(
                (cur.time.strftime("%Y-%m-%d %H:%M:%S UTC") if cur.time else cur.label), "muted"
            )
        self._update_play_button(self.state.playing)
        self._update_provenance()
        self._update_telemetry_footer()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        try:
            if event.type() == event.Type.WindowStateChange and self.isMinimized():
                if not self._force_quit and self.tray_icon is not None and self.tray_icon.isVisible():
                    cfg = getattr(self.state, "config", None)
                    if cfg is not None and bool(getattr(cfg, "minimize_to_tray", False)):
                        QTimer.singleShot(0, self.hide)
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self.state.set_playing(False)
        if getattr(self.state, "_desk", None) is not None:
            self.state.cancel_ai()
        if self._location_dialog is not None:
            try:
                self._location_dialog.close()
            except RuntimeError:
                pass
        self._stop_polling()
        shutdown = getattr(self.state, "shutdown_live_feeds", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                pass
        for timer_name in ("_footer_timer", "_countdown_timer"):
            timer = getattr(self, timer_name, None)
            if timer is not None:
                try:
                    timer.stop()
                except RuntimeError:
                    pass
        cfg = getattr(self.state, "config", None)
        if (not self._force_quit and self.tray_icon is not None and self.tray_icon.isVisible()
                and cfg is not None and bool(getattr(cfg, "close_to_tray", False))):
            self._save_geometry()
            event.ignore()
            self.hide()
            return
        if not _truthy_env("MIST_DISABLE_GEOMETRY_SAVE"):
            self._save_geometry()
        self._force_quit = True
        if self.tray_icon is not None:
            self.tray_icon.hide()
        self._closed = True
        super().closeEvent(event)
