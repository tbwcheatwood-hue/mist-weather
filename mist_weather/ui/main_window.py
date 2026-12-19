"""MIST main window: daily-driver shell, workspaces, shared cursor and AI pane."""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
from datetime import datetime
from typing import Any

from PySide6.QtCore import QByteArray, QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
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
from ..util import format_age, format_local, format_utc, parse_time, utcnow
from .ai_pane import AIPane
from .radar_room import RadarRoomWorkspace
from .storm_lab import StormLabWorkspace
from .theme import AMBER, MUTED, role
from .today import TodayWorkspace
from .widgets import BrandMark, Pill, TimelineBar, logo_pixmap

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

        title = QLabel("Settings")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        note = QLabel("Changes are stored in your local MIST config. No cloud account or API key is used.")
        note.setObjectName("small")
        note.setWordWrap(True)
        root.addWidget(note)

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
        root.addWidget(units)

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
        root.addWidget(poll)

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
        root.addWidget(ai)

        # Tray + notifications
        tray_box = QFrame()
        tray_box.setObjectName("card")
        tl = QFormLayout(tray_box)
        tl.setContentsMargins(14, 12, 14, 12)
        tl.setVerticalSpacing(7)
        self.notify_warning_check = QCheckBox("Notify for new or upgraded Warnings")
        self.notify_watch_check = QCheckBox("Notify for new or upgraded Watches")
        self.notify_advisories_check = QCheckBox("Notify for new Advisories (off by default)")
        self.tray_enabled_check = QCheckBox("Show system tray icon when a tray is available")
        self.minimize_to_tray_check = QCheckBox("Minimize to tray instead of taskbar")
        self.close_to_tray_check = QCheckBox("Close button hides MIST to tray")
        self.notify_warning_check.setChecked(True)
        self.notify_watch_check.setChecked(True)
        self.tray_enabled_check.setChecked(True)
        for w in (self.notify_warning_check, self.notify_watch_check, self.notify_advisories_check,
                  self.tray_enabled_check, self.minimize_to_tray_check, self.close_to_tray_check):
            tl.addRow(w)
        root.addWidget(tray_box)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setProperty("role", "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.load_from_config(config)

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
        self._location_dialog: LocationDialog | None = None
        self._settings_dialog: SettingsDialog | None = None
        self._geo_jobs: set = set()
        self.setWindowTitle(f"{APP_NAME} — {APP_LONG_NAME}")
        self.setWindowIcon(logo_pixmap(128))
        self.resize(1500, 950)
        self.setMinimumSize(1180, 760)
        self._build()
        self._wire()
        self._restore_geometry()
        self._update_mode()
        self._update_workspace(self.state.workspace)
        self._update_provenance()
        self._update_timeline_controls()
        self._update_freshness()
        self._populate_header_locations()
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

        # ---- persistent top bar ----
        self.top_bar = QWidget()
        self.top_bar.setObjectName("topBar")
        self.top_bar.setFixedHeight(66)
        tb = QHBoxLayout(self.top_bar)
        tb.setContentsMargins(14, 8, 12, 8)
        tb.setSpacing(7)
        tb.addWidget(BrandMark(34))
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
        sep.setFixedHeight(30)
        tb.addSpacing(2)
        tb.addWidget(sep)
        tb.addSpacing(1)

        self.nav_buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("today", "Today", "Current conditions, forecast and official alerts (Ctrl+1)"),
            ("radar", "Radar Room", "2D radar map and shared timeline (Ctrl+2)"),
            ("storm", "Storm Lab", "3D volume, vertical slice and data inspector (Ctrl+3)"),
        ):
            b = QPushButton(label)
            self.nav_buttons[key] = b
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(tip)
            b.setAccessibleName(label)
            b.clicked.connect(lambda _=False, k=key: self.state.set_workspace(k))
            tb.addWidget(b)

        # Persistent Saved Location switcher + manager.
        self.location_combo = QComboBox()
        self.location_combo.setObjectName("savedLocationSwitcher")
        self.location_combo.setMinimumWidth(148)
        self.location_combo.setMaximumWidth(190)
        self.location_combo.setToolTip("Switch between saved locations")
        self.location_combo.setAccessibleName("Saved location switcher")
        self.location_combo.currentIndexChanged.connect(self._on_header_location_changed)
        tb.addWidget(self.location_combo)
        self.locations_btn = QPushButton("Locations")
        self.locations_btn.setObjectName("locationsButton")
        self.locations_btn.setProperty("role", "ghost")
        self.locations_btn.setToolTip("Search for a place and manage saved locations")
        self.locations_btn.clicked.connect(self.open_locations)
        tb.addWidget(self.locations_btn)
        tb.addStretch(1)

        self.freshness_label = QLabel("")
        self.freshness_label.setObjectName("headerFreshness")
        self.freshness_label.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        self.freshness_label.setToolTip("Independent freshness of forecast, observation and alert feeds")
        tb.addWidget(self.freshness_label)

        self.mode_pill = Pill("LOADING", "muted")
        self.mode_pill.setObjectName("headerModePill")
        self.mode_pill.setToolTip("Data mode. LIVE, REPLAY, cached and unavailable states are never mixed silently.")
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
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setObjectName("settingsButton")
        self.settings_btn.setProperty("role", "ghost")
        self.settings_btn.setToolTip("Units, polling intervals, AI endpoint, notifications and tray")
        self.settings_btn.clicked.connect(self.open_settings)
        tb.addWidget(self.settings_btn)
        self.present_btn = QPushButton("Present")
        self.present_btn.setProperty("role", "ghost")
        self.present_btn.setToolTip("Presentation view: hide controls, keep mode and provenance (F11)")
        self.present_btn.clicked.connect(lambda: self.state.set_presentation(not self.state.presentation))
        tb.addWidget(self.present_btn)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("headerRefreshButton")
        self.refresh_btn.setProperty("role", "primary")
        self.refresh_btn.setToolTip("Refresh weather for the selected place (Ctrl+R / F5)")
        self.refresh_btn.clicked.connect(self.state.refresh)
        tb.addWidget(self.refresh_btn)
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

        self.setStyleSheet("QStatusBar { background: #07111d; color: #a9bccf; font-size: 10px; }")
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
            ("configChanged", self._on_config_changed),
            ("appModeChanged", self._on_app_mode_changed),
            ("alertNotification", self._on_alert_notification),
            ("pollingStatus", lambda msg: self._show_poll_status(str(msg))),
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
        self._update_provenance()

    def _on_offline_changed(self, offline: bool) -> None:
        self.offline_btn.blockSignals(True)
        self.offline_btn.setChecked(offline)
        self.offline_btn.setText("Offline: ON" if offline else "Offline")
        self.offline_btn.blockSignals(False)
        self._update_mode()
        self._update_freshness()
        self._apply_polling_for_mode()

    def _on_offline_toggled(self, checked: bool) -> None:
        self.offline_btn.setText("Offline: ON" if checked else "Offline")
        self.state.set_offline(checked)

    def _on_app_mode_changed(self, mode) -> None:
        self._update_mode()
        self._update_freshness()
        self._populate_header_locations()
        self._apply_polling_for_mode()
        self._update_tray_tooltip()

    def _on_config_changed(self) -> None:
        self._update_polling_intervals()
        self._refresh_tray_visibility()
        self._update_freshness()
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
        saved = list(getattr(self.state, "saved_locations", []) or [])
        if saved:
            entries = list(saved)
            for place in getattr(self.state, "places", []) or []:
                if getattr(place, "sample", False) or getattr(place, "kind", "") == "sample":
                    if all(getattr(x, "id", "") != getattr(place, "id", "") for x in entries):
                        entries.append(place)
            return entries
        return list(getattr(self.state, "places", []) or [])

    def _populate_header_locations(self) -> None:
        combo = getattr(self, "location_combo", None)
        if combo is None:
            return
        self._syncing_location = True
        try:
            combo.blockSignals(True)
            combo.clear()
            place = getattr(self.state, "place", None)
            current_id = getattr(place, "id", "")
            wanted = -1
            for i, loc in enumerate(self._header_locations()):
                lid = getattr(loc, "id", "")
                is_sample = bool(getattr(loc, "sample", False) or getattr(loc, "kind", "") == "sample"
                                 or getattr(loc, "is_sample", False))
                name = getattr(loc, "name", "") or getattr(loc, "label", "")
                text = f"Replay: {name} (sample)" if is_sample else (getattr(loc, "label", None) or name)
                combo.addItem(text, lid)
                if lid == current_id:
                    wanted = i
            if wanted < 0 and place is not None:
                combo.addItem(getattr(place, "label", current_id), current_id)
                wanted = combo.count() - 1
            if wanted >= 0:
                combo.setCurrentIndex(wanted)
        finally:
            combo.blockSignals(False)
            self._syncing_location = False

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
        loc = self._locate_entry(lid)
        if loc is None:
            return
        is_sample = bool(getattr(loc, "sample", False) or getattr(loc, "kind", "") == "sample"
                         or getattr(loc, "is_sample", False))
        if is_sample:
            set_mode = getattr(self.state, "set_app_mode", None)
            if callable(set_mode):
                try:
                    set_mode(AppMode.REPLAY)
                except Exception:
                    pass
            load = getattr(self.state, "load_place", None)
            to_place = getattr(loc, "to_place", None)
            if callable(load):
                load(to_place() if callable(to_place) else loc)
            return
        switch = getattr(self.state, "switch_location", None)
        if callable(switch):
            try:
                switch(lid)
                return
            except Exception:
                pass
        load = getattr(self.state, "load_place", None)
        to_place = getattr(loc, "to_place", None)
        if callable(load):
            load(to_place() if callable(to_place) else loc)

    # ---- dialogs --------------------------------------------------------
    def open_locations(self) -> LocationDialog:
        dialog = LocationDialog(self.state, self)
        self._location_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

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
        self.tray_icon.setToolTip(f"{APP_NAME} · {temp}{text} · {mode}")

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
