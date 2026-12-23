"""Today workspace: a ten-second forecast with honest states and sources.

The widget rebuilds its body from ``AppState`` on every meaningful state change.
That costs a few milliseconds and guarantees that a previous location's data can
never remain on screen while a new location loads. Alerts are always rendered,
with or without the AI desk.
"""
from __future__ import annotations

import os
from datetime import datetime, time as dtime, timedelta

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..contracts import (
    DEFAULT_DRY_WINDOW_PRESETS,
    AlertFeed,
    DailyPeriod,
    DryWindowPreset,
    FeedStatus,
    HourlyPeriod,
    Observation,
    OfficialAlert,
    SpcLocationRisk,
    StormCellTrack,
    SupplementalMetrics,
    WeatherSnapshot,
)
from ..analysis.dry_window import (
    available_forecast_days,
    find_driest_two_hour_window,
    find_window_for_day,
)
from ..util import (
    format_age,
    format_local,
    format_utc,
    get_zone,
    iso_utc,
    to_local,
    to_utc,
    utcnow,
)
from .theme import ACCENT, AMBER, MUTED, SEVERE_AMBER, TEXT_PRIMARY, TEXT_SECONDARY, role
from .widgets import (
    AqiBadge,
    Card,
    CompassWidget,
    DryWindowHeatbar,
    ForecastCurveWidget,
    HLine,
    Pill,
    PressureTrendBadge,
    SevereAlertMiniMapCard,
    SpcRiskPill,
    SplineForecastChart,
    StormCellPill,
    SunProgressBar,
    TempRangeBar,
    UvBadge,
    WindBarChartWidget,
    parse_wind_direction,
    populate_location_combo,
    select_state_location,
)

ROW_FONT_FAMILY = "DejaVu Sans Mono"


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------
def _fmt_temp(value: float | None, *, degree_only: bool = False, unit: str = "F") -> str:
    if value is None:
        return "—"
    if unit == "C":
        converted = (float(value) - 32.0) * 5.0 / 9.0
        return f"{converted:.0f}{'°' if degree_only else '°C'}"
    return f"{value:.0f}{'°' if degree_only else '°F'}"


def _fmt_pop(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:g}%"


def _fmt_wind(value: float | None, unit: str = "mph") -> str:
    if value is None:
        return "—"
    if unit == "kmh":
        return f"{float(value) * 1.609344:.0f} km/h"
    if unit == "ms":
        return f"{float(value) * 0.44704:.0f} m/s"
    return f"{value:.0f} mph"


def _fmt_pressure(value: float | None, unit: str = "inHg") -> str:
    if value is None:
        return "—"
    if unit == "hPa":
        return f"{float(value) * 33.8639:.0f} hPa"
    return f"{float(value):.2f} inHg"


def _fmt_distance(value: float | None, unit: str = "mi") -> str:
    if value is None:
        return "—"
    if unit == "km":
        return f"{float(value) * 1.609344:.1f} km"
    return f"{float(value):.1f} mi"


def _fmt_precip(value: float | None, unit: str = "in") -> str:
    if value is None:
        return "—"
    if unit == "mm":
        return f"{float(value) * 25.4:g} mm"
    return f"{value:g} in"


def _units_for(state) -> dict[str, str]:
    cfg = getattr(state, "config", None)
    temp = str(getattr(cfg, "temperature_unit", "F") or "F").upper()
    wind = str(getattr(cfg, "wind_unit", "mph") or "mph")
    pressure = str(getattr(cfg, "pressure_unit", "inHg") or "inHg")
    distance = str(getattr(cfg, "distance_unit", "mi") or "mi")
    precip = str(getattr(cfg, "precip_unit", "in") or "in")
    return {
        "temperature_unit": "C" if temp == "C" else "F",
        "wind_unit": wind if wind in {"mph", "kmh", "ms"} else "mph",
        "pressure_unit": "hPa" if pressure == "hPa" else "inHg",
        "distance_unit": "km" if distance == "km" else "mi",
        "precip_unit": "mm" if precip == "mm" else "in",
    }


def _unit_labels(units: dict[str, str]) -> dict[str, str]:
    return {
        "temperature": "°C" if units["temperature_unit"] == "C" else "°F",
        "wind": {"mph": "mph", "kmh": "km/h", "ms": "m/s"}[units["wind_unit"]],
        "pressure": units["pressure_unit"],
        "distance": units["distance_unit"],
        "precip": units["precip_unit"],
    }


def _hour_label(dt: datetime, tz_name: str, reference_date=None) -> str:
    local = to_local(dt, tz_name)
    if local is None:
        return "—"
    hour = local.strftime("%I %p").lstrip("0")
    if reference_date is not None and local.date() != reference_date:
        hour = f"{local.strftime('%a')} {hour}"
    return hour


def _parse_iso_for_ui(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return to_utc(value)
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return to_utc(parsed)


def _short_detail(text: str, limit: int = 170) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def _safe_desktop_open(url: str) -> None:
    if url:
        QDesktopServices.openUrl(QUrl(url))


def compute_next_shift(
    hourly: list[HourlyPeriod],
    tz_name: str,
    now: datetime | None = None,
    *,
    horizon_hours: int = 24,
) -> str | None:
    """Describe the next meaningful rise in rain chance or wind in the next 24 h.

    Rules are deterministic and deliberately modest:
      * rain: a rise of at least 15 percentage points, or reaching at least 40%
        from below 40% with a rise of at least 10 points;
      * wind/gust: a rise of at least 10 mph using gust when present, else wind;
      * missing hours are skipped and named, never treated as zero;
      * the earliest period with a qualifying shift is reported.
    """
    now_utc = to_utc(now or utcnow())
    upcoming = sorted(
        (p for p in hourly if p.end is not None and to_utc(p.end) > now_utc
         and to_utc(p.start) < now_utc + timedelta(hours=horizon_hours)),
        key=lambda p: to_utc(p.start),
    )
    if not upcoming:
        return None
    reference_date = to_local(upcoming[0].start, tz_name).date()

    def hour_for(i: int) -> str:
        return _hour_label(upcoming[i].start, tz_name, reference_date)

    events: dict[int, list[str]] = {}

    # --- rain chance ---
    last_idx: int | None = None
    for i, period in enumerate(upcoming):
        if period.pop_percent is None:
            continue
        pop = float(period.pop_percent)
        if last_idx is not None:
            prev = float(upcoming[last_idx].pop_percent)  # type: ignore[arg-type]
            rise = pop - prev
            qualifies = rise >= 15.0 or (prev < 40.0 <= pop and rise >= 10.0)
            if qualifies:
                skipped = i - last_idx - 1
                note = ""
                if skipped:
                    missing = ", ".join(hour_for(j) for j in range(last_idx + 1, i))
                    note = f" ({missing} missing)"
                events.setdefault(i, []).append(
                    f"Rain chance rises from {prev:g}% at {hour_for(last_idx)} "
                    f"to {pop:g}% at {hour_for(i)}{note}"
                )
        last_idx = i

    # --- wind or gust ---
    last_wind_idx: int | None = None
    for i, period in enumerate(upcoming):
        gust = period.wind_gust_mph if period.wind_gust_mph is not None else period.wind_speed_mph
        if gust is None:
            continue
        speed = float(gust)
        if last_wind_idx is not None:
            prev_period = upcoming[last_wind_idx]
            prev_gust = prev_period.wind_gust_mph if prev_period.wind_gust_mph is not None else prev_period.wind_speed_mph
            if prev_gust is not None:
                prev = float(prev_gust)
                if speed - prev >= 10.0:
                    skipped = i - last_wind_idx - 1
                    note = ""
                    if skipped:
                        missing = ", ".join(hour_for(j) for j in range(last_wind_idx + 1, i))
                        note = f" ({missing} missing)"
                    events.setdefault(i, []).append(
                        f"Wind or gust increases from {prev:g} mph at {hour_for(last_wind_idx)} "
                        f"to {speed:g} mph at {hour_for(i)}{note}"
                    )
        last_wind_idx = i

    if not events:
        return None
    first = min(events)
    return " · ".join(events[first])


def _visible_hourly(hourly: list[HourlyPeriod], tz_name: str, now: datetime, limit: int = 30) -> list[HourlyPeriod]:
    """Rows from today's local 10 AM through about the next 36 hours."""
    tz = get_zone(tz_name)
    local_now = to_local(now, tz_name) or now
    start_local = datetime.combine(local_now.date(), dtime(10, 0), tzinfo=tz)
    start_utc = to_utc(start_local)
    end_utc = start_utc + timedelta(hours=36)
    rows = [
        p for p in sorted(hourly, key=lambda p: to_utc(p.start))
        if to_utc(p.end) > start_utc and to_utc(p.start) <= end_utc
    ]
    return rows[:limit]


def _observation_metric_rows(obs: Observation, tz_name: str, now: datetime,
                             units: dict[str, str] | None = None) -> list[tuple[str, str, str]]:
    """(label, value, note) rows. Missing values are an em dash, never zero."""
    u = units or {"temperature_unit": "F", "wind_unit": "mph", "pressure_unit": "inHg",
                  "distance_unit": "mi", "precip_unit": "in"}
    rows: list[tuple[str, str, str]] = [
        ("WIND", _fmt_wind(obs.wind_speed_mph, u["wind_unit"]), ""),
    ]
    if obs.wind_gust_mph is not None:
        rows.append(("GUSTS", _fmt_wind(obs.wind_gust_mph, u["wind_unit"]), ""))
    rows.extend([
        ("HUMIDITY", "—" if obs.humidity_percent is None else f"{obs.humidity_percent:.0f}%", ""),
        ("PRESSURE", _fmt_pressure(obs.pressure_inhg, u["pressure_unit"]), ""),
        ("VISIBILITY", _fmt_distance(obs.visibility_mi, u["distance_unit"]), ""),
        ("DEW POINT", _fmt_temp(obs.dewpoint_f, unit=u["temperature_unit"]), ""),
    ])
    if obs.feels_like_f is not None:
        rows.append(("FEELS LIKE", _fmt_temp(obs.feels_like_f, unit=u["temperature_unit"]),
                     obs.feels_like_basis or "Provided"))
    return rows


# ---------------------------------------------------------------------------
# Supplement helpers (AQI / UV / wind direction / pressure trend)
# ---------------------------------------------------------------------------
def aqi_category(aqi: int | float | None) -> tuple[str, str, str]:
    """Return (label, color, tone-name) for a US AQI value."""
    if aqi is None:
        return ("AQI —", "#8fa4ba", "muted")
    value = float(aqi)
    if value <= 50:
        return ("Good", "#58d6a3", "live")
    if value <= 100:
        return ("Moderate", "#ffc65a", "amber")
    if value <= 150:
        return ("Unhealthy for sensitive groups", "#ff9f43", "amber")
    if value <= 200:
        return ("Unhealthy", "#ff6b6b", "red")
    if value <= 300:
        return ("Very unhealthy", "#c792ea", "red")
    return ("Hazardous", "#ff7bd5", "red")


def uv_category(uv: float | None) -> str:
    if uv is None:
        return "—"
    if uv < 3:
        return "Low"
    if uv < 6:
        return "Moderate"
    if uv < 8:
        return "High"
    if uv < 11:
        return "Very high"
    return "Extreme"


def _wind_direction_for(obs: Observation | None, snapshot: WeatherSnapshot | None, tz: str) -> float | None:
    if obs is None:
        return None
    direct = getattr(obs, "wind_direction_deg", None)
    if direct is None:
        direct = getattr(obs, "wind_direction", None)
    deg = parse_wind_direction(direct)
    if deg is not None:
        return deg
    # Fall back to the nearest hourly period's wind text when it names a cardinal direction.
    if snapshot is not None:
        for p in sorted(snapshot.hourly, key=lambda x: to_utc(x.start)):
            parsed = parse_wind_direction(getattr(p, "wind_speed_text", ""))
            if parsed is not None:
                return parsed
    return None


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
class TodayWorkspace(QWidget):
    locationSearchRequested = Signal()

    def __init__(self, state, parent=None, *, compact: bool = False):
        super().__init__(parent)
        self.state = state
        self.compact = bool(compact)
        self._row_map: dict[str, QPushButton] = {}
        self._hourly_scroll: QScrollArea | None = None
        self._last_place_id: str | None = getattr(getattr(state, "place", None), "id", None)
        self._spc_risk: SpcLocationRisk | None = None
        self._approaching_cell: StormCellTrack | None = None
        self.forecast_chart: ForecastCurveWidget | SplineForecastChart | None = None
        self.spline_chart: SplineForecastChart | None = None
        self.heatbar: DryWindowHeatbar | None = None
        self.alert_minimap = None
        self.spc_pill: SpcRiskPill | None = None
        self.cell_pill: StormCellPill | None = None
        self.aqi_badge: AqiBadge | None = None
        self.uv_badge: UvBadge | None = None
        self.pressure_badge: PressureTrendBadge | None = None
        self.wind_chart: WindBarChartWidget | None = None
        self.wind_compass: CompassWidget | None = None
        self.sun_progress: SunProgressBar | None = None
        self.dry_preset_combo: QComboBox | None = None
        self.dry_day_combo: QComboBox | None = None
        self._dry_day_offset: int = 0
        self.dry_max_pop_spin: QDoubleSpinBox | None = None
        self.dry_max_wind_spin: QDoubleSpinBox | None = None
        self.dry_min_temp_spin: QDoubleSpinBox | None = None
        self.dry_max_temp_spin: QDoubleSpinBox | None = None
        self.dry_duration_spin: QSpinBox | None = None
        self.dry_result_headline: QLabel | None = None
        self.dry_result_detail: QLabel | None = None
        self._dry_result = None
        self._selected_preset_obj: DryWindowPreset | None = None
        self._pressure_history: dict[str, list[tuple[datetime, float]]] = {}
        self._pending_scroll_key = ""
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.timeout.connect(self._apply_pending_scroll)
        self.setObjectName("todayWorkspace")
        self.setMinimumWidth(240 if self.compact else 480)
        self._narrow_columns: bool | None = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8) if self.compact else root.setContentsMargins(22, 16, 22, 10)
        root.setSpacing(8 if self.compact else 12)

        # ---- persistent header ----
        header = QWidget(self)
        header.setObjectName("todayHeader")
        h = QHBoxLayout(header)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title = QLabel("Today")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Useful before it’s spectacular")
        subtitle.setObjectName("small")
        subtitle.setProperty("role", "todaySubtitle")
        subtitle.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._subtitle = subtitle
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        h.addLayout(title_col)
        h.addStretch(1)

        loc_label = QLabel("LOCATION")
        loc_label.setObjectName("small")
        h.addWidget(loc_label)

        self.place_combo = QComboBox()
        self.place_combo.setObjectName("placeCombo")
        self.place_combo.setMinimumWidth(170)
        self.place_combo.setAccessibleName("Choose location")
        self.place_combo.setToolTip("Current location. Use Manage to search for another place.")
        h.addWidget(self.place_combo)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("refreshButton")
        self.refresh_btn.setProperty("role", "ghost")
        self.refresh_btn.setToolTip("Refresh forecast, observation and official alerts")
        self.refresh_btn.setAccessibleName("Refresh weather")
        h.addWidget(self.refresh_btn)

        self.severe_badge = QLabel("SPC — · CELL — · RADAR —")
        self.severe_badge.setObjectName("todaySevereBadge")
        self.severe_badge.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px; font-weight: 600;")
        self.severe_badge.setToolTip("Severe status: SPC Day 1 risk · nearest tracked cell ETA · live radar feed age")
        h.addWidget(self.severe_badge)

        self.mode_pill = Pill("LOADING", "muted")
        self.mode_pill.setObjectName("modePill")
        h.addWidget(self.mode_pill)

        self.header = header
        header.setVisible(not self.compact)
        root.addWidget(header)

        # ---- rebuilt body ----
        self.body = QWidget(self)
        self.body.setObjectName("todayBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(0)
        root.addWidget(self.body, 1)

        # ---- signals ----
        self.place_combo.currentIndexChanged.connect(self._on_place_changed)
        self.refresh_btn.clicked.connect(self._on_refresh)
        state.snapshotChanged.connect(self.refresh)
        state.alertsChanged.connect(self.refresh)
        state.weatherBusy.connect(self._on_busy)
        state.periodFocusChanged.connect(self._on_period_focus)
        state.aiAnswer.connect(self._on_ai_answer)
        state.offlineChanged.connect(self.refresh)
        state.settingsChanged.connect(self._on_settings_changed)
        for sig_name in ("locationsChanged", "configChanged", "appModeChanged", "alertHistoryChanged"):
            sig = getattr(state, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(self.refresh)
                except Exception:
                    pass

        self._populate_places()
        self._update_header()
        self._rebuild()

    # ---- public refresh hooks ----------------------------------------
    def refresh(self) -> None:
        """Rebuild header and body from the current state."""
        pid = getattr(getattr(self.state, "place", None), "id", None)
        if pid != self._last_place_id:
            # A different location starts with the configured preset, not the previous custom edits.
            self._selected_preset_obj = None
            self._dry_day_offset = 0
            self._last_place_id = pid
        self._populate_places()
        self._update_header()
        self._rebuild()

    # ---- header -------------------------------------------------------
    def _place_entries(self) -> list:
        """Union of saved locations (if state exposes them) and built-in places."""
        from .widgets import location_entries
        return location_entries(self.state)

    def _populate_places(self) -> None:
        populate_location_combo(self.place_combo, self.state)

    def _find_place(self, place_id: str):
        for place in self._place_entries():
            if getattr(place, "id", "") == place_id:
                return place
        return None

    def _load_sample_place(self, place) -> None:
        to_place = getattr(place, "to_place", None)
        base_place = to_place() if callable(to_place) else place
        set_mode = getattr(self.state, "set_app_mode", None)
        if callable(set_mode):
            try:
                from ..contracts import AppMode
                set_mode(AppMode.REPLAY)
            except Exception:
                pass
        # state.set_app_mode(REPLAY) loads the sample itself; avoid a duplicate fetch.
        if getattr(getattr(self.state, "place", None), "id", None) != getattr(base_place, "id", None):
            load = getattr(self.state, "load_place", None)
            if callable(load):
                load(base_place)

    def _on_place_changed(self, index: int) -> None:
        if index < 0:
            return
        place_id = self.place_combo.itemData(index)
        if not place_id or place_id == getattr(getattr(self.state, "place", None), "id", None):
            return
        select_state_location(self.state, place_id)

    def _on_refresh(self) -> None:
        if not self.state.weather_loading:
            self.state.refresh()

    def _on_busy(self, busy: bool, _message: str = "") -> None:
        self._update_header()

    def _update_header(self) -> None:
        loading = bool(self.state.weather_loading)
        self.refresh_btn.setEnabled(not loading)
        self.refresh_btn.setText("Refreshing…" if loading else "Refresh")
        mode = self.state.mode_label()
        if self.state.snapshot is None and self.state.weather_error and not loading:
            mode = "ERROR"
        if (getattr(self.state, "location_configured", True) is False
                and self.state.snapshot is None and not loading):
            mode = "UNCONFIGURED"
        if mode == "LIVE":
            self.mode_pill.set_state("LIVE", "live")
        elif mode == "SAMPLE DATA":
            self.mode_pill.set_state("SAMPLE DATA", "amber")
        elif mode in {"REPLAY MODE", "REPLAY"}:
            self.mode_pill.set_state("REPLAY MODE", "amber")
        elif mode == "CACHED":
            self.mode_pill.set_state("CACHED · STALE", "amber")
        elif mode == "LOADING":
            self.mode_pill.set_state("LOADING", "muted")
        elif mode == "ERROR":
            self.mode_pill.set_state("ERROR", "red")
        elif mode == "UNCONFIGURED":
            self.mode_pill.set_state("SET LOCATION", "muted")
        else:
            self.mode_pill.set_state("NO DATA", "muted")

    def _on_settings_changed(self) -> None:
        self.refresh()

    # ---- body rebuild -------------------------------------------------
    def _clear_body(self) -> None:
        self._row_map = {}
        self._hourly_scroll = None
        self.forecast_chart = None
        self.spline_chart = None
        self.heatbar = None
        self.dry_day_combo = None
        self.alert_minimap = None
        self.spc_pill = None
        self.cell_pill = None
        self.aqi_badge = None
        self.uv_badge = None
        self.pressure_badge = None
        self.wind_chart = None
        self.wind_compass = None
        self.sun_progress = None
        while self.body_layout.count():
            item = self.body_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    @staticmethod
    def _clear_layout(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                TodayWorkspace._clear_layout(item.layout())

    def _rebuild(self) -> None:
        self._clear_body()
        self._update_header()
        snapshot: WeatherSnapshot | None = self.state.snapshot

        if snapshot is None:
            unconfigured = getattr(self.state, "location_configured", True) is False
            if unconfigured and not self.state.weather_loading and not self.state.weather_error:
                if self.compact:
                    self._build_compact_empty_state(
                        "Set your home location",
                        "Open Location Search to add a US ZIP code, city, or coordinates.",
                        loading=False,
                    )
                else:
                    self._build_setup_state()
            elif self.state.weather_loading:
                label = getattr(getattr(self.state, "place", None), "label", "your location")
                title = f"Loading {label}…"
                detail = (
                    "Fetching the weather forecast, the nearest station observation and official alerts. "
                    "No previous location’s data is shown."
                )
                if self.compact:
                    self._build_compact_empty_state(title, detail, loading=True)
                else:
                    self._build_empty_state(title, detail, loading=True)
            elif self.state.weather_error:
                label = getattr(getattr(self.state, "place", None), "label", "location")
                title = f"Could not load {label}"
                detail = (
                    f"{self.state.weather_error} No previous location’s data is shown. "
                    "Check your connection and retry, or open a labelled replay from the mode controls."
                )
                if self.compact:
                    self._build_compact_empty_state(title, detail, loading=False)
                else:
                    self._build_empty_state(title, detail, loading=False)
            else:
                label = getattr(getattr(self.state, "place", None), "label", "your location")
                title = f"No weather loaded for {label}"
                detail = (
                    "Choose Refresh to request live weather data."
                )
                if self.compact:
                    self._build_compact_empty_state(title, detail, loading=False)
                else:
                    self._build_empty_state(title, detail, loading=False)
            return

        sample = bool(getattr(snapshot.location, "sample", False) or snapshot.mode == "sample")
        app_mode = getattr(self.state, "app_mode", None)
        replay_mode = getattr(app_mode, "value", str(app_mode or "")).lower() == "replay"
        if self.compact:
            self._build_compact(snapshot, sample, replay_mode)
            return

        # Scroll page for the whole Today body.
        scroll = QScrollArea()
        scroll.setObjectName("todayScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("todayContent")
        v = QVBoxLayout(content)
        v.setContentsMargins(0, 0, 8, 10)
        v.setSpacing(12)

        if sample:
            v.addWidget(self._build_sample_banner(snapshot))
        elif replay_mode:
            v.addWidget(self._build_replay_banner())

        narrow = self.width() < 900
        self._narrow_columns = narrow
        if hasattr(self, "_subtitle"):
            self._subtitle.setVisible(not narrow)
        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self._build_current_card(snapshot, sample))
        left.addWidget(self._build_supplemental_card(snapshot))
        left_wrap = QWidget()
        left_wrap.setLayout(left)

        right = QVBoxLayout()
        right.setSpacing(12)
        right.addWidget(self._build_alerts_card())
        right.addWidget(self._build_alert_trends_card())
        right.addWidget(self._build_next_shift_card(snapshot))
        right.addWidget(self._build_dry_window_card(snapshot))
        right.addWidget(self._build_charts_card(snapshot))
        right.addWidget(self._build_hourly_card(snapshot))
        right.addWidget(self._build_daily_card(snapshot))
        right_wrap = QWidget()
        right_wrap.setLayout(right)

        if narrow:
            # Stacked single-column layout for narrow center panes (1280x720).
            columns = QVBoxLayout()
            columns.setSpacing(12)
            columns.setAlignment(Qt.AlignTop)
            left_wrap.setMinimumWidth(0)
            right_wrap.setMinimumWidth(0)
            columns.addWidget(left_wrap)
            columns.addWidget(right_wrap)
            v.addLayout(columns)
        else:
            columns = QHBoxLayout()
            columns.setSpacing(16)
            columns.setAlignment(Qt.AlignTop)
            left_wrap.setFixedWidth(334)
            columns.addWidget(left_wrap, 0, Qt.AlignTop)
            right_wrap.setMinimumWidth(360)
            columns.addWidget(right_wrap, 1)
            v.addLayout(columns)
        v.addWidget(self._build_footer(snapshot, sample))
        scroll.setWidget(content)
        self.body_layout.addWidget(scroll)
        self._apply_tactical_state()

        if self.state.selected_period_key in self._row_map:
            self._scroll_to_selected()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.compact or not hasattr(self, "body_layout"):
            return
        narrow = self.width() < 900
        sub = getattr(self, "_subtitle", None)
        if sub is not None and sub.isHidden() == (not narrow):
            sub.setVisible(not narrow)
        if self._narrow_columns is not None and narrow != self._narrow_columns:
            QTimer.singleShot(0, self._rebuild)

    # ---- tactical live feeds (SPC outlook, approaching cell) ----------
    def set_spc_risk(self, risk: SpcLocationRisk | None) -> None:
        """Feed the active location's SPC outlook risk into the SPC pill."""
        self._spc_risk = risk if isinstance(risk, SpcLocationRisk) else None
        self._apply_tactical_state()

    def set_approaching_cell(self, cell: StormCellTrack | None) -> None:
        """Feed the nearest approaching tracked storm cell into the ETA pill."""
        self._approaching_cell = cell if isinstance(cell, StormCellTrack) else None
        self._apply_tactical_state()

    def _apply_tactical_state(self) -> None:
        if self.spc_pill is not None:
            self.spc_pill.set_risk(self._spc_risk)
        if self.cell_pill is not None:
            self.cell_pill.set_cell(self._approaching_cell)
        badge = getattr(self, "severe_badge", None)
        if badge is not None:
            try:
                from .severe_status import severe_status_text
                text = severe_status_text(self.state)
            except Exception:
                text = "SPC — · CELL — · RADAR —"
            badge.setText(text)
            badge.setToolTip("Severe status: " + text)

    # ---- compact telemetry rail mode ----------------------------------
    def _build_compact(self, snapshot: WeatherSnapshot, sample: bool, replay_mode: bool) -> None:
        scroll = QScrollArea()
        scroll.setObjectName("todayScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        content.setObjectName("todayContent")
        v = QVBoxLayout(content)
        v.setContentsMargins(0, 0, 2, 8)
        v.setSpacing(8)
        v.addWidget(self._build_compact_current_card(snapshot, sample))
        v.addWidget(self._build_compact_alert_card(snapshot))
        v.addWidget(self._build_compact_dry_card(snapshot))
        v.addWidget(self._build_compact_chart_card(snapshot))
        v.addStretch(1)
        scroll.setWidget(content)
        self.body_layout.addWidget(scroll)
        self._apply_tactical_state()

    def _build_compact_empty_state(self, title: str, detail: str, *, loading: bool) -> None:
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        card = Card()
        card.setObjectName("compactEmptyCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 12, 12, 12)
        cl.setSpacing(6)
        pill = Pill("LOADING" if loading else self.mode_pill.text() or "NO DATA",
                    "amber" if loading else "muted")
        cl.addWidget(pill, 0, Qt.AlignLeft)
        t = QLabel(title)
        t.setObjectName("emptyStateTitle")
        t.setWordWrap(True)
        t.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 14px; font-weight: 700;")
        cl.addWidget(t)
        d = QLabel(detail)
        d.setObjectName("emptyStateDetail")
        d.setWordWrap(True)
        d.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        cl.addWidget(d)
        if not loading:
            retry = QPushButton("Retry")
            retry.setProperty("role", "primary")
            retry.clicked.connect(self.state.refresh)
            cl.addWidget(retry, 0, Qt.AlignLeft)
        lay.addWidget(card)
        self.body_layout.addWidget(wrap)

    def _build_compact_current_card(self, snapshot: WeatherSnapshot, sample: bool) -> QWidget:
        card = Card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 11, 12, 11)
        lay.setSpacing(6)
        top = QHBoxLayout()
        sec = QLabel("CURRENT CONDITIONS")
        sec.setObjectName("sectionTitle")
        top.addWidget(sec)
        top.addStretch(1)
        if sample:
            pill = Pill("SAMPLE", "amber")
            pill.setObjectName("samplePill")
            top.addWidget(pill)
        lay.addLayout(top)

        loc = QLabel(snapshot.location.label)
        loc.setObjectName("currentLocation")
        loc.setWordWrap(True)
        loc.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")
        lay.addWidget(loc)

        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        obs: Observation | None = snapshot.current
        obs_status: FeedStatus = snapshot.observation_status
        obs_available = obs is not None and obs_status.state != "unavailable"
        units = self._units()

        hero = QHBoxLayout()
        hero.setSpacing(8)
        temp_label = QLabel(_fmt_temp(obs.temperature_f if obs_available and obs else None,
                                      degree_only=True, unit=units["temperature_unit"]))
        temp_label.setObjectName("currentTemp")
        temp_label.setStyleSheet(f"font-size: 46px; font-weight: 300; color: {TEXT_PRIMARY}; letter-spacing: -1.5px;")
        hero.addWidget(temp_label, 0, Qt.AlignVCenter)
        cond_col = QVBoxLayout()
        cond_col.setSpacing(1)
        condition = (obs.text_description if obs_available and obs and obs.text_description else
                     ("Observation unavailable" if not obs_available else "Condition not reported"))
        cond_label = QLabel(condition)
        cond_label.setObjectName("currentCondition")
        cond_label.setWordWrap(True)
        cond_label.setStyleSheet("font-size: 12px; font-weight: 650; color: #dce8f4;")
        cond_col.addWidget(cond_label)
        if obs_available and obs:
            feels_text = _fmt_temp(obs.feels_like_f, unit=units["temperature_unit"])
            dew_text = _fmt_temp(obs.dewpoint_f, unit=units["temperature_unit"])
            hero_note = QLabel(f"Feels like {feels_text} · Dew {dew_text}")
            hero_note.setObjectName("heroFeelsLine")
            hero_note.setWordWrap(True)
            hero_note.setStyleSheet("color: #c9d7e5; font-size: 10px;")
            cond_col.addWidget(hero_note)
            age = format_age(obs.timestamp, utcnow())
            obs_line = QLabel(f"Observed {format_local(obs.timestamp, tz)} · {age}")
        else:
            obs_line = QLabel("No station reading — missing is not zero.")
        obs_line.setObjectName("observationLine")
        obs_line.setWordWrap(True)
        obs_line.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 9px;")
        cond_col.addWidget(obs_line)
        cond_col.addStretch(1)
        hero.addLayout(cond_col, 1)
        lay.addLayout(hero)

        if obs_available and obs:
            compass_row = QHBoxLayout()
            compass_row.setSpacing(8)
            compass = CompassWidget()
            compass.setObjectName("windCompass")
            compass.setFixedSize(62, 62)
            direction_deg = _wind_direction_for(obs, snapshot, tz)
            compass.set_wind(direction_deg, obs.wind_speed_mph, obs.wind_gust_mph,
                             wind_unit=units["wind_unit"])
            self.wind_compass = compass
            compass_row.addWidget(compass)
            wind_col = QVBoxLayout()
            wind_col.setSpacing(1)
            wind_val = QLabel(_fmt_wind(obs.wind_speed_mph, units["wind_unit"])
                              + (f" G {_fmt_wind(obs.wind_gust_mph, units['wind_unit'])}" if obs.wind_gust_mph is not None else ""))
            wind_val.setObjectName("compactWindValue")
            wind_val.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 13px; font-weight: 650;")
            if direction_deg is None:
                dir_text = "Direction not supplied"
            else:
                names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
                card_name = names[int((direction_deg + 11.25) // 22.5) % 16]
                dir_text = f"From {card_name} ({direction_deg:.0f}°)"
            wind_dir = QLabel(dir_text)
            wind_dir.setObjectName("windDirectionValue")
            wind_dir.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")
            wind_dir.setWordWrap(True)
            wind_col.addStretch(1)
            wind_col.addWidget(wind_val)
            wind_col.addWidget(wind_dir)
            wind_col.addStretch(1)
            compass_row.addLayout(wind_col, 1)
            lay.addLayout(compass_row)
            lay.addWidget(HLine())

            grid = QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(4)
            metrics = [
                ("HUMIDITY", "—" if obs.humidity_percent is None else f"{obs.humidity_percent:.0f}%"),
                ("DEW POINT", _fmt_temp(obs.dewpoint_f, unit=units["temperature_unit"])),
                ("BAROMETER", _fmt_pressure(obs.pressure_inhg, units["pressure_unit"])),
            ]
            for i, (name, value) in enumerate(metrics):
                cell = QVBoxLayout()
                cell.setSpacing(0)
                k = QLabel(name)
                k.setObjectName("metricLabel")
                k.setStyleSheet(f"color: {MUTED}; font-size: 8px; font-weight: 700; letter-spacing: 0.8px;")
                val = QLabel(value)
                val.setObjectName("metricValue")
                val.setProperty("metric", name.lower().replace(" ", "_"))
                val.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px; font-weight: 600;")
                cell.addWidget(k)
                cell.addWidget(val)
                cell_w = QWidget()
                cell_w.setLayout(cell)
                grid.addWidget(cell_w, 0, i)
            lay.addLayout(grid)

            pills = QHBoxLayout()
            pills.setSpacing(5)
            sup = self._supplemental_for(snapshot)
            aqi_badge = AqiBadge()
            aqi_badge.set_aqi(getattr(sup, "us_aqi", None) if sup is not None else None)
            self.aqi_badge = aqi_badge
            pills.addWidget(aqi_badge)
            uv_badge = UvBadge()
            uv_badge.set_uv(getattr(sup, "uv_index", None) if sup is not None else None)
            self.uv_badge = uv_badge
            pills.addWidget(uv_badge)
            pills.addStretch(1)
            lay.addLayout(pills)
            self.spc_pill = SpcRiskPill()
            pills2 = QHBoxLayout()
            pills2.setSpacing(5)
            pills2.addWidget(self.spc_pill)
            self.pressure_badge = PressureTrendBadge()
            trend = self._pressure_delta(snapshot, obs)
            self.pressure_badge.set_trend(trend, self._units()["pressure_unit"])
            pills2.addWidget(self.pressure_badge)
            pills2.addStretch(1)
            lay.addLayout(pills2)
        else:
            detail = obs_status.detail or "The nearest station observation could not be retrieved."
            unavail = QLabel(f"Observation unavailable — {detail}")
            unavail.setObjectName("observationUnavailable")
            unavail.setWordWrap(True)
            unavail.setStyleSheet(
                "background: #211a10; border: 1px solid #6b552c; border-radius: 8px; "
                "color: #ffe2ad; font-size: 10px; padding: 6px;"
            )
            lay.addWidget(unavail)
            self.spc_pill = SpcRiskPill()
            lay.addWidget(self.spc_pill, 0, Qt.AlignLeft)
        return card

    def _pressure_delta(self, snapshot: WeatherSnapshot, obs: Observation) -> float | None:
        """Real successive-reading pressure delta only; None when not available."""
        if obs.pressure_inhg is None:
            return None
        place_id = getattr(snapshot.location, "id", "place")
        stamp = to_utc(obs.timestamp) if obs.timestamp else utcnow()
        history = self._pressure_history.setdefault(place_id, [])
        if not history or history[-1][0] != stamp:
            history.append((stamp, float(obs.pressure_inhg)))
            del history[:-8]
        if len(history) < 2:
            return None
        prev_t, prev_p = history[-2]
        cur_t, cur_p = history[-1]
        hours = (cur_t - prev_t).total_seconds() / 3600.0
        if hours <= 0 or hours > 12:
            return None
        return cur_p - prev_p

    def _build_alert_trends_card(self) -> QWidget:
        """Show last-24-hour alert history changes from local state."""
        card = Card()
        card.setObjectName("alertTrendsCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(5)
        sec = QLabel("ALERT HISTORY · LAST 24 HOURS")
        sec.setObjectName("sectionTitle")
        lay.addWidget(sec)
        trends = getattr(self.state, "alert_trends", None) or {}
        total = int(trends.get("total", 0) or 0)
        if total <= 0:
            text = "No alert changes recorded in the last 24 hours."
            if not trends.get("has_data"):
                text = "No alert history recorded yet for this location."
            color = TEXT_SECONDARY
        else:
            new = int(trends.get("new", 0) or 0)
            up = int(trends.get("upgraded", 0) or 0)
            cancelled = int(trends.get("cancelled", 0) or 0)
            active = int(trends.get("active", 0) or 0)
            text = (f"{total} change(s): {new} new · {up} upgraded · {cancelled} cancelled · "
                    f"{active} currently active")
            by_event = trends.get("by_event") or {}
            if by_event:
                top = sorted(by_event.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[:3]
                text += " — " + ", ".join(f"{name} x{count}" for name, count in top)
            color = SEVERE_AMBER if (up or new) else TEXT_SECONDARY
        label = QLabel(text)
        label.setObjectName("alertTrendsText")
        label.setWordWrap(True)
        label.setStyleSheet(f"color: {color}; font-size: 12px;")
        lay.addWidget(label)
        items = trends.get("items") or []
        if items:
            latest = items[0]
            line = QLabel(f"Latest: {latest.get('event', 'Alert')} — {latest.get('lifecycle', '')}")
            line.setObjectName("alertTrendsLatest")
            line.setStyleSheet("color: #b7c8d9; font-size: 11px;")
            line.setWordWrap(True)
            lay.addWidget(line)
        return card

    def _build_compact_alert_card(self, snapshot: WeatherSnapshot) -> QWidget:
        feed: AlertFeed | None = self.state.alerts
        state_name = feed.state if feed is not None else "unavailable"
        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        loc = snapshot.location
        loc_pair = (getattr(loc, "lat", None), getattr(loc, "lon", None))
        current: list[OfficialAlert] = []
        if state_name == "active" and feed is not None:
            current = feed.current_alerts()
        if current:
            alert = current[0]
            severe = SevereAlertMiniMapCard()
            severe.setObjectName("severeAlertCard")
            severe.set_alert(alert, tz=tz, location=loc_pair)
            self.alert_minimap = severe.map
            card = Card()
            cl = QVBoxLayout(card)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(6)
            cl.addWidget(severe)
            extra = (len(current) - 1)
            if extra > 0:
                more = QLabel(f"+{extra} more active official alert(s) in the Today tab")
                more.setStyleSheet(f"color: {SEVERE_AMBER}; font-size: 10px;")
                more.setContentsMargins(6, 0, 6, 0)
                cl.addWidget(more)
            self.cell_pill = StormCellPill()
            cl.addWidget(self.cell_pill, 0, Qt.AlignLeft)
            return card
        # No active alert polygon: compact status card + approaching cell pill.
        card = Card()
        card.setObjectName("compactAlertCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(5)
        sec = QLabel("OFFICIAL ALERTS")
        sec.setObjectName("sectionTitle")
        lay.addWidget(sec)
        if state_name == "none":
            msg, color = "No active alerts returned for this location.", TEXT_SECONDARY
        elif state_name == "sample":
            msg, color = "Sample city — official alerts not checked.", SEVERE_AMBER
        elif state_name == "replay":
            msg, color = "Historical replay — archived alerts are not current.", SEVERE_AMBER
        else:
            msg, color = "Alert feed unavailable — this is not an all-clear.", SEVERE_AMBER
        status = QLabel(msg)
        status.setObjectName("compactAlertStatus")
        status.setWordWrap(True)
        status.setStyleSheet(f"color: {color}; font-size: 11px;")
        lay.addWidget(status)
        self.cell_pill = StormCellPill()
        lay.addWidget(self.cell_pill, 0, Qt.AlignLeft)
        return card

    def _build_compact_dry_card(self, snapshot: WeatherSnapshot) -> QWidget:
        card = Card()
        card.setObjectName("dryWindowCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(5)
        sec = QLabel("CUSTOM DRY-WINDOW SOLVER")
        sec.setObjectName("sectionTitle")
        lay.addWidget(sec)
        self.dry_preset_combo = QComboBox()
        self.dry_preset_combo.setObjectName("dryPresetCombo")
        presets = self._available_presets()
        for preset in presets:
            if self.dry_preset_combo.findText(preset.name) < 0:
                self.dry_preset_combo.addItem(preset.name)
        if self.dry_preset_combo.findText("Custom") < 0:
            self.dry_preset_combo.addItem("Custom")
        active_name = self._active_preset_name()
        selected_obj = self._selected_preset_obj
        if selected_obj is not None:
            if self.dry_preset_combo.findText(selected_obj.name) < 0:
                self.dry_preset_combo.addItem(selected_obj.name)
            self.dry_preset_combo.setCurrentText(selected_obj.name)
        elif self.dry_preset_combo.findText(active_name) >= 0:
            self.dry_preset_combo.setCurrentText(active_name)
        self.dry_preset_combo.setToolTip("Choose an outdoor activity preset.")
        lay.addWidget(self.dry_preset_combo)
        self.dry_day_combo = QComboBox()
        self.dry_day_combo.setObjectName("dryDayCombo")
        self.dry_day_combo.setToolTip("Plan the outdoor window for today or a future forecast day.")
        self.dry_day_combo.setAccessibleName("Choose planning day")
        self._populate_dry_day_combo(self.dry_day_combo, snapshot)
        lay.addWidget(self.dry_day_combo)

        self.dry_result_headline = QLabel("")
        self.dry_result_headline.setObjectName("dryWindowHeadline")
        self.dry_result_headline.setWordWrap(True)
        self.dry_result_headline.setStyleSheet("font-size: 15px; font-weight: 800; color: #22c55e;")
        lay.addWidget(self.dry_result_headline)
        self.dry_result_detail = QLabel("")
        self.dry_result_detail.setObjectName("dryWindowDetail")
        self.dry_result_detail.setWordWrap(True)
        self.dry_result_detail.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")

        heatbar = DryWindowHeatbar()
        heatbar.setObjectName("dryWindowHeatbar")
        self.heatbar = heatbar
        lay.addWidget(heatbar)
        lay.addWidget(self.dry_result_detail)

        initial = selected_obj if selected_obj is not None else (
            self._preset_for_name(active_name) if active_name != "Custom" else DryWindowPreset("Custom"))
        self._dry_result = self._solve_preset(snapshot, initial)
        self._show_dry_result(self._dry_result)
        self.dry_preset_combo.currentTextChanged.connect(self._on_preset_combo_changed)
        self.dry_day_combo.currentIndexChanged.connect(self._on_dry_day_changed)
        return card

    def _build_compact_chart_card(self, snapshot: WeatherSnapshot) -> QWidget:
        card = Card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(4)
        sec = QLabel("COMPACT 48-HOUR")
        sec.setObjectName("sectionTitle")
        lay.addWidget(sec)
        hint = QLabel("Temperature · Precip Probability")
        hint.setObjectName("small")
        lay.addWidget(hint)
        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        now = utcnow()
        ordered = sorted(snapshot.hourly or [], key=lambda p: to_utc(p.start))
        upcoming = [p for p in ordered if to_utc(p.end) > now][:48] or ordered[:48]
        if not upcoming:
            msg = QLabel("Forecast unavailable — charts need hourly periods.")
            msg.setObjectName("chartsUnavailable")
            msg.setWordWrap(True)
            msg.setStyleSheet("color: #ffe2ad; font-size: 11px;")
            lay.addWidget(msg)
            return card
        chart = SplineForecastChart()
        chart.setObjectName("compactSplineChart")
        chart.set_periods(upcoming, tz, temperature_unit=self._units()["temperature_unit"])
        self.spline_chart = chart
        self.forecast_chart = chart
        lay.addWidget(chart)
        return card

    # ---- empty / loading ---------------------------------------------
    def _build_empty_state(self, title: str, detail: str, *, loading: bool) -> None:
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 40, 0, 0)
        lay.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        card = Card()
        card.setMinimumWidth(420)
        card.setMaximumWidth(640)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(28, 26, 28, 26)
        cl.setSpacing(10)
        pill = Pill("LOADING" if loading else "NO DATA", "amber" if loading else "muted")
        pill.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        cl.addWidget(pill, 0, Qt.AlignLeft)
        t = QLabel(title)
        t.setObjectName("emptyStateTitle")
        t.setWordWrap(True)
        f = QFont(); f.setPointSize(17); f.setBold(True); t.setFont(f)
        cl.addWidget(t)
        d = QLabel(detail)
        d.setObjectName("emptyStateDetail")
        d.setObjectName("body")
        d.setWordWrap(True)
        d.setStyleSheet("color: #b7c8d9; font-size: 13px;")
        d.setObjectName("emptyStateDetail")
        cl.addWidget(d)
        if not loading:
            row = QHBoxLayout()
            retry = QPushButton("Retry")
            retry.setProperty("role", "primary")
            retry.clicked.connect(self.state.refresh)
            row.addWidget(retry)
            row.addStretch(1)
            cl.addLayout(row)
        lay.addWidget(card, 0, Qt.AlignHCenter)
        self.body_layout.addWidget(wrap)

    def _build_sample_banner(self, snapshot: WeatherSnapshot) -> QWidget:
        banner = QFrame()
        banner.setObjectName("sampleBanner")
        banner.setStyleSheet(
            "QFrame#sampleBanner { background: #2a2418; border: 1px solid #7d5e2b; border-radius: 10px; }"
        )
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)
        pill = Pill("SAMPLE DATA", "amber")
        lay.addWidget(pill, 0, Qt.AlignTop)
        text = QLabel(
            f"{snapshot.location.label} is a fictional sample city. Forecast and observations are fixture data, "
            "not live weather. No official alert check is made for this place."
        )
        text.setObjectName("sampleBannerText")
        text.setWordWrap(True)
        text.setStyleSheet("color: #ffe3ad; font-size: 12px;")
        lay.addWidget(text, 1)
        return banner

    def _build_setup_state(self) -> None:
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 40, 0, 0)
        lay.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        card = Card()
        card.setMinimumWidth(420)
        card.setMaximumWidth(640)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(28, 26, 28, 26)
        cl.setSpacing(10)
        pill = Pill("LIVE MODE · SET LOCATION", "amber")
        pill.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        cl.addWidget(pill, 0, Qt.AlignLeft)
        title = QLabel("Set your home location")
        title.setObjectName("emptyStateTitle")
        title.setWordWrap(True)
        f = QFont(); f.setPointSize(17); f.setBold(True); title.setFont(f)
        cl.addWidget(title)
        detail = QLabel(
            "MIST starts in LIVE mode and does not show fixture data for a real location. "
            "Open Location Search to add a US ZIP code, \"City, ST\", or coordinates."
        )
        detail.setObjectName("emptyStateDetail")
        detail.setWordWrap(True)
        detail.setStyleSheet("color: #b7c8d9; font-size: 13px;")
        cl.addWidget(detail)
        btn = QPushButton("Search for a location…")
        btn.setProperty("role", "primary")
        btn.setObjectName("openLocationSearchButton")
        btn.clicked.connect(self.locationSearchRequested.emit)
        row = QHBoxLayout()
        row.addWidget(btn)
        row.addStretch(1)
        cl.addLayout(row)
        lay.addWidget(card, 0, Qt.AlignHCenter)
        self.body_layout.addWidget(wrap)

    def _build_replay_banner(self) -> QWidget:
        banner = QFrame()
        banner.setObjectName("replayBanner")
        banner.setStyleSheet(
            "QFrame#replayBanner { background: #2a2418; border: 1px solid #7d5e2b; border-radius: 10px; }"
        )
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)
        lay.addWidget(Pill("REPLAY MODE", "amber"), 0, Qt.AlignTop)
        text = QLabel(
            "Replay mode: automatic live polling is off. Bundled historical storm data and the labelled "
            "sample city are shown for demonstration; they are not current weather or current alerts."
        )
        text.setObjectName("replayBannerText")
        text.setWordWrap(True)
        text.setStyleSheet("color: #ffe3ad; font-size: 12px;")
        lay.addWidget(text, 1)
        return banner

    def _units(self) -> dict[str, str]:
        return _units_for(self.state)

    def _supplemental_for(self, snapshot: WeatherSnapshot) -> SupplementalMetrics | None:
        sup = getattr(self.state, "supplemental", None)
        if sup is None:
            sup = getattr(snapshot, "supplemental", None)
        return sup

    def _build_supplemental_card(self, snapshot: WeatherSnapshot) -> QWidget:
        sup = self._supplemental_for(snapshot)
        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        card = Card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)
        top = QHBoxLayout()
        sec = QLabel("ENVIRONMENT")
        sec.setObjectName("sectionTitle")
        top.addWidget(sec)
        top.addStretch(1)
        self.spc_pill = SpcRiskPill()
        self.spc_pill.set_risk(self._spc_risk)
        top.addWidget(self.spc_pill)
        if sup is not None and getattr(sup, "stale", False):
            top.addWidget(Pill("STALE", "amber"))
        lay.addLayout(top)

        aqi_val = getattr(sup, "us_aqi", None) if sup is not None else None
        cat, color, tone_name = aqi_category(aqi_val)
        aqi_row = QHBoxLayout()
        aqi_row.setSpacing(8)
        aqi_text = "AQI —" if aqi_val is None else f"AQI {int(aqi_val)} · {cat}"
        aqi_pill = Pill(aqi_text, tone_name)
        aqi_pill.setObjectName("aqiPill")
        aqi_pill.setToolTip("US Air Quality Index from Open-Meteo air quality data" if aqi_val is not None
                            else "Air quality data is not available.")
        aqi_row.addWidget(aqi_pill)
        aqi_row.addStretch(1)
        lay.addLayout(aqi_row)

        pm = getattr(sup, "pm25", None) if sup is not None else None
        ozone = getattr(sup, "ozone", None) if sup is not None else None
        aqi_note = QLabel(
            "PM2.5 " + ("—" if pm is None else f"{pm:g} µg/m³")
            + "  ·  Ozone " + ("—" if ozone is None else f"{ozone:g} µg/m³")
        )
        aqi_note.setObjectName("aqiPollutantLine")
        aqi_note.setWordWrap(True)
        aqi_note.setStyleSheet("color: #9fb3c7; font-size: 10px;")
        lay.addWidget(aqi_note)

        uv_val = getattr(sup, "uv_index", None) if sup is not None else None
        uv_text = "UV —" if uv_val is None else f"UV {float(uv_val):g} · {uv_category(uv_val)}"
        uv_label = QLabel(uv_text)
        uv_label.setObjectName("uvLabel")
        uv_label.setStyleSheet("color: #e7d6ad; font-size: 12px; font-weight: 650;")
        uv_label.setToolTip("UV index from Open-Meteo" if uv_val is not None else "UV index is not available.")
        lay.addWidget(uv_label)

        sunrise = getattr(sup, "sunrise", None) if sup is not None else None
        sunset = getattr(sup, "sunset", None) if sup is not None else None
        bar = SunProgressBar()
        bar.setObjectName("sunProgress")
        bar.set_times(sunrise, sunset)
        self.sun_progress = bar
        lay.addWidget(bar)
        rise_text = format_local(_parse_iso_for_ui(sunrise), tz, "%I:%M %p").lstrip("0") if sunrise else "—"
        set_text = format_local(_parse_iso_for_ui(sunset), tz, "%I:%M %p").lstrip("0") if sunset else "—"
        sun_line = QLabel(f"Sunrise {rise_text}  ·  Sunset {set_text}")
        sun_line.setObjectName("sunTimesLabel")
        sun_line.setStyleSheet("color: #9fb3c7; font-size: 10px;")
        lay.addWidget(sun_line)

        precip_bits = []
        if sup is not None:
            precip_unit = self._units()["precip_unit"]
            if getattr(sup, "precip_24h_in", None) is not None:
                precip_bits.append(f"24h rain {_fmt_precip(sup.precip_24h_in, precip_unit)}")
            if getattr(sup, "precip_48h_in", None) is not None:
                precip_bits.append(f"48h rain {_fmt_precip(sup.precip_48h_in, precip_unit)}")
        if precip_bits:
            precip_line = QLabel("  ·  ".join(precip_bits))
            precip_line.setObjectName("precipTotalsLine")
            precip_line.setStyleSheet("color: #9fb3c7; font-size: 10px;")
            lay.addWidget(precip_line)
        src = QLabel("Enrichment: Open-Meteo (air quality, UV, sun times, precipitation)" if sup is not None else
                     "Open-Meteo enrichment is not available for this reading.")
        src.setObjectName("supplementalSourceLine")
        src.setWordWrap(True)
        src.setStyleSheet("color: #7f95ab; font-size: 9px;")
        lay.addWidget(src)
        return card

    def _build_charts_card(self, snapshot: WeatherSnapshot) -> QWidget:
        card = Card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 12)
        lay.setSpacing(6)
        top = QHBoxLayout()
        sec = QLabel("48-HOUR TRENDS")
        sec.setObjectName("sectionTitle")
        top.addWidget(sec)
        hint = QLabel("temperature · rain chance · wind / gust  ·  gaps mean missing data")
        hint.setObjectName("small")
        top.addWidget(hint)
        top.addStretch(1)
        lay.addLayout(top)
        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        now = utcnow()
        ordered = sorted(snapshot.hourly or [], key=lambda p: to_utc(p.start))
        upcoming = [p for p in ordered if to_utc(p.end) > now][:48]
        if not upcoming:
            upcoming = ordered[:48]
        if not upcoming:
            msg = QLabel("Forecast unavailable — charts need hourly forecast periods.")
            msg.setObjectName("chartsUnavailable")
            msg.setWordWrap(True)
            msg.setStyleSheet("color: #ffe2ad; font-size: 12px;")
            lay.addWidget(msg)
            return card
        curve = ForecastCurveWidget()
        curve.setObjectName("forecastCurve")
        units = self._units()
        curve.set_periods(upcoming, tz,
                          highlight_keys=getattr(self.state, "highlight_period_keys", set()),
                          selected_key=getattr(self.state, "selected_period_key", ""),
                          temperature_unit=units["temperature_unit"])
        self.forecast_chart = curve
        lay.addWidget(curve)
        wind = WindBarChartWidget()
        wind.setObjectName("windBarChart")
        wind.set_periods(upcoming, tz, wind_unit=units["wind_unit"])
        self.wind_chart = wind
        lay.addWidget(wind)
        return card

    def _available_presets(self) -> list[DryWindowPreset]:
        cfg = getattr(self.state, "config", None)
        raw = getattr(cfg, "dry_window_presets", None) if cfg is not None else None
        if raw:
            out: list[DryWindowPreset] = []
            for item in raw:
                if isinstance(item, DryWindowPreset):
                    out.append(item)
                elif isinstance(item, dict):
                    try:
                        out.append(DryWindowPreset(**item))
                    except TypeError:
                        pass
            if out:
                return out
        return list(DEFAULT_DRY_WINDOW_PRESETS)

    def _active_preset_name(self) -> str:
        cfg = getattr(self.state, "config", None)
        name = getattr(cfg, "active_dry_window_preset", "") if cfg is not None else ""
        if not name:
            saved = None
            cache = getattr(self.state, "cache", None)
            if cache is not None and hasattr(cache, "get_setting"):
                try:
                    saved = cache.get_setting("dry_window_preset", None)
                except Exception:
                    saved = None
            if isinstance(saved, dict):
                name = str(saved.get("name", ""))
        names = [p.name for p in self._available_presets()]
        if name in names:
            return name
        return names[0] if names else "Custom"

    def _preset_from_controls(self) -> DryWindowPreset:
        name = self.dry_preset_combo.currentText().strip() if self.dry_preset_combo is not None else "Custom"
        if self.dry_max_pop_spin is None:
            if name and name != "Custom":
                return self._preset_for_name(name)
            if self._selected_preset_obj is not None:
                return self._selected_preset_obj
            return DryWindowPreset(name=name or "Custom")
        max_pop = float(self.dry_max_pop_spin.value())
        wind_v = float(self.dry_max_wind_spin.value()) if self.dry_max_wind_spin is not None else -1.0
        min_t = float(self.dry_min_temp_spin.value()) if self.dry_min_temp_spin is not None else -99.0
        max_t = float(self.dry_max_temp_spin.value()) if self.dry_max_temp_spin is not None else 130.0
        duration = int(self.dry_duration_spin.value()) if self.dry_duration_spin is not None else 2
        return DryWindowPreset(
            name=name or "Custom",
            max_precip_prob=max_pop,
            max_wind_mph=None if wind_v < 0 else wind_v,
            min_temp_f=None if min_t <= -99 else min_t,
            max_temp_f=None if max_t >= 130 else max_t,
            min_duration_hours=max(1, duration),
        )

    def _load_preset_controls(self, preset: DryWindowPreset) -> None:
        if self.dry_preset_combo is None:
            return
        for w in (self.dry_preset_combo, self.dry_max_pop_spin, self.dry_max_wind_spin,
                  self.dry_min_temp_spin, self.dry_max_temp_spin, self.dry_duration_spin):
            if w is not None:
                w.blockSignals(True)
        self.dry_max_pop_spin.setValue(float(preset.max_precip_prob))
        self.dry_max_wind_spin.setValue(-1.0 if preset.max_wind_mph is None else float(preset.max_wind_mph))
        self.dry_min_temp_spin.setValue(-99.0 if preset.min_temp_f is None else float(preset.min_temp_f))
        self.dry_max_temp_spin.setValue(130.0 if preset.max_temp_f is None else float(preset.max_temp_f))
        self.dry_duration_spin.setValue(int(preset.min_duration_hours))
        for w in (self.dry_preset_combo, self.dry_max_pop_spin, self.dry_max_wind_spin,
                  self.dry_min_temp_spin, self.dry_max_temp_spin, self.dry_duration_spin):
            if w is not None:
                w.blockSignals(False)

    def _preset_for_name(self, name: str) -> DryWindowPreset:
        for preset in self._available_presets():
            if preset.name == name:
                return preset
        return self._preset_from_controls()

    def _build_dry_window_card(self, snapshot: WeatherSnapshot) -> QWidget:
        card = Card()
        card.setObjectName("dryWindowCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)
        top = QHBoxLayout()
        sec = QLabel("OUTDOOR WINDOW SOLVER")
        sec.setObjectName("sectionTitle")
        top.addWidget(sec)
        top.addStretch(1)
        top.addWidget(QLabel("DAY"))
        self.dry_day_combo = QComboBox()
        self.dry_day_combo.setObjectName("dryDayCombo")
        self.dry_day_combo.setMinimumWidth(110)
        self.dry_day_combo.setAccessibleName("Choose planning day")
        self.dry_day_combo.setToolTip("Plan the outdoor window for today or a future forecast day.")
        self._populate_dry_day_combo(self.dry_day_combo, snapshot)
        top.addWidget(self.dry_day_combo)
        top.addWidget(QLabel("PRESET"))
        self.dry_preset_combo = QComboBox()
        self.dry_preset_combo.setObjectName("dryPresetCombo")
        self.dry_preset_combo.setMinimumWidth(210)
        presets = self._available_presets()
        active_name = self._active_preset_name()
        for preset in presets:
            if self.dry_preset_combo.findText(preset.name) < 0:
                self.dry_preset_combo.addItem(preset.name)
        if self.dry_preset_combo.findText("Custom") < 0:
            self.dry_preset_combo.addItem("Custom")
        selected_obj = self._selected_preset_obj
        if selected_obj is not None:
            if selected_obj.name not in [self.dry_preset_combo.itemText(i) for i in range(self.dry_preset_combo.count())]:
                self.dry_preset_combo.addItem(selected_obj.name)
            self.dry_preset_combo.setCurrentText(selected_obj.name)
        elif active_name in [self.dry_preset_combo.itemText(i) for i in range(self.dry_preset_combo.count())]:
            self.dry_preset_combo.setCurrentText(active_name)
        self.dry_preset_combo.setToolTip("Choose an outdoor activity preset, or Custom to edit the limits below.")
        top.addWidget(self.dry_preset_combo)
        lay.addLayout(top)

        controls = QGridLayout()
        controls.setHorizontalSpacing(10)
        controls.setVerticalSpacing(6)
        def label(text: str) -> QLabel:
            lab = QLabel(text)
            lab.setObjectName("small")
            return lab

        self.dry_max_pop_spin = QDoubleSpinBox()
        self.dry_max_pop_spin.setObjectName("dryMaxPopSpin")
        self.dry_max_pop_spin.setRange(0.0, 100.0)
        self.dry_max_pop_spin.setDecimals(0)
        self.dry_max_pop_spin.setSuffix(" %")
        self.dry_max_pop_spin.setToolTip("Maximum hourly rain chance allowed inside the window")
        self.dry_max_wind_spin = QDoubleSpinBox()
        self.dry_max_wind_spin.setObjectName("dryMaxWindSpin")
        self.dry_max_wind_spin.setRange(-1.0, 150.0)
        self.dry_max_wind_spin.setDecimals(0)
        self.dry_max_wind_spin.setSuffix(" mph")
        self.dry_max_wind_spin.setSpecialValueText("Any")
        self.dry_max_wind_spin.setToolTip("Maximum sustained wind or gust; choose Any for no wind limit")
        self.dry_min_temp_spin = QDoubleSpinBox()
        self.dry_min_temp_spin.setObjectName("dryMinTempSpin")
        self.dry_min_temp_spin.setRange(-99.0, 130.0)
        self.dry_min_temp_spin.setDecimals(0)
        self.dry_min_temp_spin.setSuffix(" °F")
        self.dry_min_temp_spin.setSpecialValueText("Any")
        self.dry_max_temp_spin = QDoubleSpinBox()
        self.dry_max_temp_spin.setObjectName("dryMaxTempSpin")
        self.dry_max_temp_spin.setRange(-99.0, 130.0)
        self.dry_max_temp_spin.setDecimals(0)
        self.dry_max_temp_spin.setSuffix(" °F")
        self.dry_max_temp_spin.setSpecialValueText("Any")
        self.dry_duration_spin = QSpinBox()
        self.dry_duration_spin.setObjectName("dryDurationSpin")
        self.dry_duration_spin.setRange(1, 6)
        self.dry_duration_spin.setSuffix(" h")

        controls.addWidget(label("Max rain chance"), 0, 0)
        controls.addWidget(self.dry_max_pop_spin, 0, 1)
        controls.addWidget(label("Max wind / gust"), 0, 2)
        controls.addWidget(self.dry_max_wind_spin, 0, 3)
        controls.addWidget(label("Min temp"), 1, 0)
        controls.addWidget(self.dry_min_temp_spin, 1, 1)
        controls.addWidget(label("Max temp"), 1, 2)
        controls.addWidget(self.dry_max_temp_spin, 1, 3)
        controls.addWidget(label("Minimum duration"), 2, 0)
        controls.addWidget(self.dry_duration_spin, 2, 1)
        lay.addLayout(controls)

        if selected_obj is not None:
            initial = selected_obj
        else:
            initial = self._preset_for_name(active_name) if active_name != "Custom" else self._preset_from_controls()
        self._load_preset_controls(initial)

        buttons = QHBoxLayout()
        self.apply_preset_btn = QPushButton("Find window")
        self.apply_preset_btn.setObjectName("dryApplyButton")
        self.apply_preset_btn.setProperty("role", "primary")
        self.apply_preset_btn.setToolTip("Solve for the best window with these limits and highlight its periods in Today")
        self.save_preset_btn = QPushButton("Save preset")
        self.save_preset_btn.setObjectName("drySaveButton")
        self.save_preset_btn.setProperty("role", "ghost")
        self.save_preset_btn.setToolTip("Save this preset as the active dry-window preset")
        buttons.addWidget(self.apply_preset_btn)
        buttons.addWidget(self.save_preset_btn)
        buttons.addStretch(1)
        lay.addLayout(buttons)

        self.dry_result_headline = QLabel("")
        self.dry_result_headline.setObjectName("dryWindowHeadline")
        self.dry_result_headline.setWordWrap(True)
        self.dry_result_headline.setStyleSheet("font-size: 14px; font-weight: 700; color: #f3f7fb;")
        self.dry_result_detail = QLabel("")
        self.dry_result_detail.setObjectName("dryWindowDetail")
        self.dry_result_detail.setWordWrap(True)
        self.dry_result_detail.setStyleSheet("font-size: 11px; color: #a9bccf;")
        lay.addWidget(self.dry_result_headline)
        lay.addWidget(self.dry_result_detail)

        self._dry_result = self._solve_preset(snapshot, initial)
        self._show_dry_result(self._dry_result)

        self.dry_preset_combo.currentTextChanged.connect(self._on_preset_combo_changed)
        self.dry_day_combo.currentIndexChanged.connect(self._on_dry_day_changed)
        self.apply_preset_btn.clicked.connect(self._apply_preset_clicked)
        self.save_preset_btn.clicked.connect(self._save_preset_clicked)
        return card

    def _populate_dry_day_combo(self, combo: QComboBox, snapshot: WeatherSnapshot | None) -> None:
        """Fill the planner day selector and clamp the stored day to covered days."""
        tz = (snapshot.timezone or snapshot.location.timezone or "UTC") if snapshot is not None else "UTC"
        choices = available_forecast_days(snapshot.hourly or [] if snapshot is not None else [], tz, now=utcnow())
        offsets = {off for off, _d, _label in choices}
        if self._dry_day_offset not in offsets:
            self._dry_day_offset = 0
        combo.blockSignals(True)
        combo.clear()
        for off, _d, label in choices:
            combo.addItem(label, off)
        idx = combo.findData(self._dry_day_offset)
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def _on_dry_day_changed(self, index: int) -> None:
        if index < 0 or self.dry_day_combo is None:
            return
        data = self.dry_day_combo.itemData(index)
        try:
            self._dry_day_offset = max(0, int(data or 0))
        except (TypeError, ValueError):
            self._dry_day_offset = 0
        preset = self._heatbar_preset()
        self._dry_result = self._solve_preset(self.state.snapshot, preset)
        self._show_dry_result(self._dry_result)

    def _solve_preset(self, snapshot: WeatherSnapshot | None, preset: DryWindowPreset):
        if snapshot is None:
            return None
        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        if self._dry_day_offset > 0:
            return find_window_for_day(
                snapshot.hourly or [], snapshot.location.label, tz, now=utcnow(),
                day_offset=self._dry_day_offset,
                source_url=snapshot.forecast_status.url or "",
                mode=getattr(snapshot, "mode", "live"),
                preset=preset,
            )
        return find_driest_two_hour_window(
            snapshot.hourly or [], snapshot.location.label, tz, now=utcnow(),
            source_url=snapshot.forecast_status.url or "",
            mode=getattr(snapshot, "mode", "live"),
            preset=preset,
        )

    def _heatbar_preset(self) -> DryWindowPreset:
        name = self.dry_preset_combo.currentText() if self.dry_preset_combo is not None else self._active_preset_name()
        if name == "Custom":
            if self.dry_max_pop_spin is not None:
                return self._preset_from_controls()
            if self._selected_preset_obj is not None:
                return self._selected_preset_obj
            return DryWindowPreset(name="Custom")
        return self._preset_for_name(name)

    def _update_heatbar(self, result=None) -> None:
        if self.heatbar is None:
            return
        snapshot = self.state.snapshot
        if snapshot is None:
            self.heatbar.set_periods([], "UTC")
            return
        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        now = utcnow()
        ordered = sorted(snapshot.hourly or [], key=lambda p: to_utc(p.start))
        upcoming = [p for p in ordered if to_utc(p.end) > now] or ordered
        if self._dry_day_offset > 0:
            tzinfo = get_zone(tz)
            target = now.astimezone(tzinfo).date() + timedelta(days=self._dry_day_offset)
            day_periods = [p for p in ordered if to_utc(p.start).astimezone(tzinfo).date() == target]
            if day_periods:
                self.heatbar.set_periods(day_periods, tz, preset=self._heatbar_preset(), now=now, result=result, limit=12)
                return
        self.heatbar.set_periods(upcoming, tz, preset=self._heatbar_preset(), now=now, result=result, limit=12)

    def _show_dry_result(self, result) -> None:
        if self.dry_result_headline is None or self.dry_result_detail is None:
            return
        self._update_heatbar(result)
        if result is None:
            self.dry_result_headline.setText("No forecast periods available for the solver")
            self.dry_result_detail.setText("The solver needs hourly forecast periods with rain chance, wind and temperature.")
            return
        if self.compact and self.heatbar is not None and self.heatbar.segments:
            headline = self.heatbar.headline_text
            if self.heatbar.window_text:
                headline += f"  ·  {self.heatbar.window_text}"
            if self._dry_day_offset > 0 and getattr(result, "relative_day_label", ""):
                headline = f"{result.relative_day_label}: {headline}"
            self.dry_result_headline.setText(headline)
            good = self.heatbar.good_count > 0
            self.dry_result_headline.setStyleSheet(
                f"font-size: 14px; font-weight: 800; color: {'#22c55e' if good else SEVERE_AMBER};"
            )
            detail = _short_detail(result.explanation, 180)
        else:
            self.dry_result_headline.setText(result.headline)
            detail = result.explanation
        self.dry_result_detail.setText(detail)
        self.dry_result_detail.setToolTip(result.explanation)

    def _on_preset_combo_changed(self, name: str) -> None:
        if name == "Custom":
            self._selected_preset_obj = None
            self._update_heatbar(self._dry_result)
            return
        preset = self._preset_for_name(name)
        self._selected_preset_obj = preset
        self._load_preset_controls(preset)
        self._dry_result = self._solve_preset(self.state.snapshot, preset)
        self._show_dry_result(self._dry_result)

    def _apply_preset_clicked(self) -> None:
        preset = self._preset_from_controls()
        self._selected_preset_obj = preset
        cfg = getattr(self.state, "config", None)
        if cfg is not None:
            try:
                cfg.active_dry_window_preset = preset.name
            except Exception:
                pass
        self._dry_result = self._solve_preset(self.state.snapshot, preset)
        self._show_dry_result(self._dry_result)
        if self._dry_result is not None and self._dry_result.status == "best" and self._dry_result.best is not None:
            keys = list(self._dry_result.used_period_keys)
            self.state.highlight_period_keys = set(keys)
            self.state.selected_period_key = keys[0] if keys else ""
            if hasattr(self.state, "focus_period") and self.state.selected_period_key:
                try:
                    self.state.focus_period(self.state.selected_period_key)
                except Exception:
                    pass
            # Update rows and charts in place, then rebuild to reflect current result.
            self.refresh()
        else:
            self.state.highlight_period_keys = set()
            self.state.selected_period_key = ""
            self.refresh()
        self.state.statusMessage.emit(f"Outdoor window solved with {preset.name} limits.")

    def _save_preset_clicked(self) -> None:
        preset = self._preset_from_controls()
        self._persist_preset(preset)
        self._apply_preset_clicked()

    def _persist_preset(self, preset: DryWindowPreset) -> None:
        cfg = getattr(self.state, "config", None)
        if cfg is not None:
            try:
                cfg.active_dry_window_preset = preset.name
                existing = [p for p in self._available_presets() if p.name != preset.name]
                existing.append(preset)
                cfg.dry_window_presets = existing
            except Exception:
                pass
            if "PYTEST_CURRENT_TEST" not in os.environ:
                try:
                    from ..config import save_config
                    save_config(cfg)
                except Exception:
                    pass
            sig = getattr(self.state, "configChanged", None)
            if sig is not None and hasattr(sig, "emit"):
                try:
                    sig.emit()
                except Exception:
                    pass
        cache = getattr(self.state, "cache", None)
        if cache is not None and hasattr(cache, "set_setting"):
            try:
                cache.set_setting("dry_window_preset", {
                    "name": preset.name,
                    "max_precip_prob": preset.max_precip_prob,
                    "max_wind_mph": preset.max_wind_mph,
                    "min_temp_f": preset.min_temp_f,
                    "max_temp_f": preset.max_temp_f,
                    "min_duration_hours": preset.min_duration_hours,
                })
            except Exception:
                pass

    # ---- current conditions ------------------------------------------
    def _build_current_card(self, snapshot: WeatherSnapshot, sample: bool) -> QWidget:
        card = Card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(8)

        sec = QLabel("CURRENT CONDITIONS")
        sec.setObjectName("sectionTitle")
        sec.setWordWrap(True)
        lay.addWidget(sec)
        if sample:
            pill = Pill("SAMPLE DATA — FICTIONAL CITY", "amber")
            pill.setObjectName("samplePill")
            lay.addWidget(pill, 0, Qt.AlignLeft)

        loc = QLabel(snapshot.location.label)
        loc.setObjectName("currentLocation")
        loc.setStyleSheet("font-size: 21px; font-weight: 700; color: #f3f7fb;")
        loc.setWordWrap(True)
        lay.addWidget(loc)

        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        now = utcnow()
        local_now = to_local(now, tz)
        date_text = local_now.strftime("%A, %B %d").replace(" 0", " ") if local_now else "Local date unavailable"
        date_label = QLabel(f"{date_text}  ·  {tz}")
        date_label.setObjectName("localDate")
        date_label.setStyleSheet("color: #8fa4ba; font-size: 12px;")
        lay.addWidget(date_label)

        obs: Observation | None = snapshot.current
        obs_status: FeedStatus = snapshot.observation_status
        obs_available = obs is not None and obs_status.state != "unavailable"

        hero = QHBoxLayout()
        hero.setSpacing(10)
        units = self._units()
        temp_label = QLabel(_fmt_temp(obs.temperature_f if obs_available and obs else None,
                                      degree_only=True, unit=units["temperature_unit"]))
        temp_label.setObjectName("currentTemp")
        temp_label.setStyleSheet(
            "font-size: 70px; font-weight: 300; color: #f3f7fb;" + ("" if temp_label.text() != "—" else " color: #8fa4ba;")
        )
        hero.addWidget(temp_label, 0, Qt.AlignVCenter)
        cond_col = QVBoxLayout()
        cond_col.setSpacing(2)
        condition = (obs.text_description if obs_available and obs and obs.text_description else
                     ("Observation unavailable" if not obs_available else "Condition not reported"))
        cond_label = QLabel(condition)
        cond_label.setObjectName("currentCondition")
        cond_label.setStyleSheet("font-size: 15px; font-weight: 650; color: #dce8f4;")
        cond_label.setWordWrap(True)
        cond_col.addWidget(cond_label)
        cond_col.addStretch(1)
        hero.addLayout(cond_col, 1)
        lay.addLayout(hero)

        if obs_available and obs:
            age = format_age(obs.timestamp, now)
            stale = " · cached, stale" if obs_status.state == "stale" else ""
            sub = QLabel(f"Observed {format_local(obs.timestamp, tz)} · {age}{stale}")
        else:
            sub = QLabel("No current station reading is shown. Missing is not zero.")
        sub.setObjectName("observationLine")
        sub.setStyleSheet("color: #8fa4ba; font-size: 11px;")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        if obs_available and obs:
            feels_text = _fmt_temp(obs.feels_like_f, unit=units["temperature_unit"])
            dew_text = _fmt_temp(obs.dewpoint_f, unit=units["temperature_unit"])
            hero_note = QLabel(f"Feels like {feels_text}  ·  Dew point {dew_text}")
            hero_note.setObjectName("heroFeelsLine")
            hero_note.setWordWrap(True)
            hero_note.setStyleSheet("color: #c9d7e5; font-size: 12px; font-weight: 500;")
            hero_note.setToolTip(
                f"Feels-like basis: {obs.feels_like_basis}" if obs.feels_like_f is not None and obs.feels_like_basis
                else "Feels-like or dew point not reported — shown as —, never as zero."
            )
            lay.addWidget(hero_note)
            station = QLabel(f"Station {obs.station_id} · {obs.station_name}")
            station.setObjectName("stationLine")
            station.setStyleSheet("color: #c9d7e5; font-size: 12px;")
            station.setWordWrap(True)
            lay.addWidget(station)
            if obs_status.state == "stale":
                stale_pill = Pill("CACHED OBSERVATION · STALE", "amber")
                stale_pill.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
                lay.addWidget(stale_pill, 0, Qt.AlignLeft)
            # Wind direction compass + direction text (em dash when the feed omits direction).
            direction_deg = _wind_direction_for(obs, snapshot, tz)
            compass_row = QHBoxLayout()
            compass_row.setSpacing(8)
            compass = CompassWidget()
            compass.setObjectName("windCompass")
            compass.set_wind(direction_deg, obs.wind_speed_mph, obs.wind_gust_mph,
                             wind_unit=units["wind_unit"])
            self.wind_compass = compass
            compass_row.addWidget(compass)
            dir_col = QVBoxLayout()
            dir_col.setSpacing(1)
            dir_cap = QLabel("WIND DIRECTION")
            dir_cap.setStyleSheet("color: #7f95ab; font-size: 9px; font-weight: 700; letter-spacing: 1px;")
            if direction_deg is None:
                dir_text = "—"
                dir_note = "Not supplied by the station feed"
            else:
                from .widgets import parse_wind_direction as _pwd  # noqa: F401
                names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
                card_name = names[int((direction_deg + 11.25) // 22.5) % 16]
                dir_text = f"From {card_name} ({direction_deg:.0f}°)"
                dir_note = "Meteorological direction: where the wind comes from"
            dir_val = QLabel(dir_text)
            dir_val.setObjectName("windDirectionValue")
            dir_val.setStyleSheet("color: #eef4fa; font-size: 14px; font-weight: 600;")
            dir_label_note = QLabel(dir_note)
            dir_label_note.setObjectName("windDirectionNote")
            dir_label_note.setWordWrap(True)
            dir_label_note.setStyleSheet("color: #8fa4ba; font-size: 9px;")
            dir_col.addWidget(dir_cap)
            dir_col.addWidget(dir_val)
            dir_col.addWidget(dir_label_note)
            dir_col.addStretch(1)
            compass_row.addLayout(dir_col, 1)
            lay.addLayout(compass_row)
            lay.addWidget(HLine())

            grid = QGridLayout()
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(10)
            metrics = _observation_metric_rows(obs, tz, now, units)
            for i, (name, value, note) in enumerate(metrics):
                cell = QVBoxLayout()
                cell.setSpacing(1)
                k = QLabel(name)
                k.setObjectName("metricLabel")
                k.setStyleSheet("color: #7f95ab; font-size: 9px; font-weight: 700; letter-spacing: 1px;")
                val = QLabel(value)
                val.setObjectName("metricValue")
                val.setProperty("metric", name.lower().replace(" ", "_"))
                val.setStyleSheet("color: #eef4fa; font-size: 14px; font-weight: 600;")
                cell.addWidget(k)
                cell.addWidget(val)
                if note:
                    n = QLabel(note)
                    n.setObjectName("metricNote")
                    n.setStyleSheet("color: #8fa4ba; font-size: 9px;")
                    n.setWordWrap(True)
                    cell.addWidget(n)
                cell.addStretch(1)
                cell_w = QWidget()
                cell_w.setLayout(cell)
                grid.addWidget(cell_w, i // 2, i % 2)
            lay.addLayout(grid)
            trend_text = self._pressure_trend_text(snapshot, obs)
            trend_label = QLabel(trend_text)
            trend_label.setObjectName("pressureTrend")
            trend_label.setWordWrap(True)
            trend_label.setStyleSheet("color: #a9bccf; font-size: 10px;")
            lay.addWidget(trend_label)
        else:
            detail = obs_status.detail or "The nearest station observation could not be retrieved."
            unavail = QLabel(f"Observation unavailable — {detail}")
            unavail.setObjectName("observationUnavailable")
            unavail.setWordWrap(True)
            unavail.setStyleSheet(
                "background: #2a2216; border: 1px solid #6b552c; border-radius: 8px; "
                "color: #ffe2ad; font-size: 12px; padding: 8px;"
            )
            lay.addWidget(unavail)

        # Which station this reading represents is already stated above. Add the
        # feed freshness in the footer, independently of the forecast.
        if obs_available and obs and obs.dewpoint_f is not None and obs.dewpoint_f > (obs.temperature_f or 999):
            pass  # No derived claims; values are shown as reported.
        lay.addStretch(1)
        return card

    def _pressure_trend_text(self, snapshot: WeatherSnapshot, obs: Observation) -> str:
        """Pressure trend from real successive readings only; no invented history."""
        if obs.pressure_inhg is None:
            return "Pressure trend — (pressure not reported)"
        place_id = getattr(snapshot.location, "id", "place")
        stamp = to_utc(obs.timestamp) if obs.timestamp else utcnow()
        history = self._pressure_history.setdefault(place_id, [])
        if not history or history[-1][0] != stamp:
            history.append((stamp, float(obs.pressure_inhg)))
            del history[:-8]
        if len(history) < 2:
            return "Pressure trend — (needs another reading; no trend invented)"
        prev_t, prev_p = history[-2]
        cur_t, cur_p = history[-1]
        hours = (cur_t - prev_t).total_seconds() / 3600.0
        delta = cur_p - prev_p
        if hours <= 0 or hours > 12:
            return "Pressure trend — (previous reading too old to compare)"
        p_unit = self._units()["pressure_unit"]
        factor = 33.8639 if p_unit == "hPa" else 1.0
        label = "hPa" if p_unit == "hPa" else "inHg"
        decimals = 1 if p_unit == "hPa" else 2
        threshold = 0.02 * factor
        if delta >= threshold:
            arrow, word = "▲", "rising"
        elif delta <= -threshold:
            arrow, word = "▼", "falling"
        else:
            arrow, word = "→", "steady"
        prev_d, cur_d, delta_d = prev_p * factor, cur_p * factor, delta * factor
        return (f"{arrow} Pressure {word} {delta_d:+.{decimals}f} {label} over {hours:.1f} h "
                f"(from {prev_d:.{decimals}f} to {cur_d:.{decimals}f} {label})")

    # ---- official alerts ---------------------------------------------
    def _build_alerts_card(self) -> QWidget:
        feed: AlertFeed | None = self.state.alerts
        state_name = feed.state if feed is not None else "unavailable"
        if state_name not in {"active", "none", "unavailable", "sample", "replay"}:
            state_name = "unavailable"

        colors = {
            "active": ("#2a1418", "#7a343b", "#ffd7d7"),
            "unavailable": ("#2a2216", "#6b552c", "#ffe2ad"),
            "none": ("#0f1d2b", "#22374c", "#e3edf7"),
            "sample": ("#122131", "#2a4158", "#d9e6f2"),
            "replay": ("#2a2418", "#7d5e2b", "#ffe2ad"),
        }
        bg, border, title_color = colors[state_name]

        frame = QFrame()
        frame.setObjectName("alertCard")
        frame.setProperty("alertState", state_name)
        frame.setStyleSheet(
            f"QFrame#alertCard {{ background: {bg}; border: 1px solid {border}; border-radius: 10px; }}"
        )
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(14, 12, 14, 13)
        lay.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)
        sec = QLabel("OFFICIAL ALERTS")
        sec.setObjectName("sectionTitle")
        header.addWidget(sec)
        header.addStretch(1)
        if state_name == "active":
            current = feed.current_alerts() if feed is not None else []
            pill = Pill(f"ACTIVE · {len(current)}", "red")
        elif state_name == "none":
            pill = Pill("NONE RETURNED", "muted")
        elif state_name == "unavailable":
            pill = Pill("FEED UNAVAILABLE", "amber")
        elif state_name == "sample":
            pill = Pill("SAMPLE · NOT CHECKED", "blue")
        else:
            pill = Pill("HISTORICAL REPLAY", "amber")
        pill.setObjectName("alertStatePill")
        header.addWidget(pill)
        self.cell_pill = StormCellPill()
        self.cell_pill.set_cell(self._approaching_cell)
        header.addWidget(self.cell_pill)
        lay.addLayout(header)

        title = QLabel()
        title.setObjectName("alertTitle")
        title.setWordWrap(True)
        title.setStyleSheet(f"color: {title_color}; font-size: 15px; font-weight: 700;")
        lay.addWidget(title)

        if state_name == "active" and feed is not None:
            current = feed.current_alerts()
            if not current:
                # Defensive: an "active" feed with no current alerts is treated as unavailable, not clear.
                frame.setProperty("alertState", "unavailable")
                title.setText("Alert feed unavailable — this is not an all-clear")
                detail = QLabel("The alert feed was marked active but contained no current alerts. Check weather.gov directly.")
                detail.setObjectName("alertDetail")
                detail.setWordWrap(True)
                lay.addWidget(detail)
                return frame
            title.setText(
                f"Official alert: {current[0].event}" if len(current) == 1
                else f"{len(current)} official alerts in effect for this location"
            )
            for alert in current:
                lay.addWidget(self._build_alert_item(alert, feed))
            if feed.detail:
                small = QLabel(feed.detail)
                small.setObjectName("alertDetail")
                small.setWordWrap(True)
                small.setStyleSheet("color: #e2c1c5; font-size: 11px;")
                lay.addWidget(small)
            return frame

        if state_name == "none" and feed is not None:
            title.setText("No active alerts returned")
            base = feed.detail or "No active alerts returned for this location."
            detail = QLabel(
                f"{base} This is not a guarantee of safety and does not replace official warning channels."
            )
            detail.setObjectName("alertDetail")
            detail.setWordWrap(True)
            detail.setStyleSheet("color: #c3d3e3; font-size: 12px;")
            lay.addWidget(detail)
            if feed.url:
                btn = QPushButton("Open NWS alerts source ↗")
                btn.setProperty("role", "link")
                btn.clicked.connect(lambda _=False, url=feed.url: _safe_desktop_open(url))
                lay.addWidget(btn, 0, Qt.AlignLeft)
            return frame

        if state_name == "sample":
            title.setText("Sample mode — official alerts not checked")
            feed_text = (feed.detail if feed is not None else "") or (
                "This sample city is fictional fixture data. MIST has not checked official alerts for any real location."
            )
            text = feed_text if "not an all-clear" in feed_text.lower() else (
                f"{feed_text} This is not an all-clear for any real location."
            )
            if feed is not None:
                current = feed.current_alerts()
                if current:
                    text += f" {len(current)} sample alert fixture(s) are for layout only and are not current warnings."
            detail = QLabel(text)
            detail.setObjectName("alertDetail")
            detail.setWordWrap(True)
            detail.setStyleSheet("color: #c3d3e3; font-size: 12px;")
            lay.addWidget(detail)
            return frame

        if state_name == "replay":
            title.setText("Historical replay — archived alerts are not current")
            feed_text = (feed.detail if feed is not None else "") or (
                "Archived alerts are historical records only."
            )
            archived = len(feed.alerts) if feed is not None else 0
            extra = f" {archived} archived alert record(s) are retained for context and are never counted as current." if archived else ""
            detail = QLabel(f"{feed_text}{extra}")
            detail.setObjectName("alertDetail")
            detail.setWordWrap(True)
            detail.setStyleSheet("color: #ffe2ad; font-size: 12px;")
            lay.addWidget(detail)
            return frame

        # unavailable
        title.setText("Alert feed unavailable — this is not an all-clear")
        feed_text = (feed.detail if feed is not None else "") or (
            "MIST could not reach the NWS active alerts feed for this location."
        )
        if "not an all-clear" not in feed_text.lower():
            feed_text += " This is not an all-clear."
        detail = QLabel(
            f"{feed_text} MIST cannot confirm whether alerts are in effect. "
            "Check weather.gov or NOAA Weather Radio for official warnings."
        )
        detail.setObjectName("alertDetail")
        detail.setWordWrap(True)
        detail.setStyleSheet("color: #ffe2ad; font-size: 12px;")
        lay.addWidget(detail)
        return frame

    def _build_alert_item(self, alert: OfficialAlert, feed: AlertFeed) -> QWidget:
        tz = self.state.snapshot.timezone if self.state.snapshot is not None else "UTC"
        item = QWidget()
        v = QVBoxLayout(item)
        v.setContentsMargins(0, 6, 0, 4)
        v.setSpacing(3)

        def add_label(text: str, name: str, *, bold: bool = False, color: str = "#f1e6e7",
                      size: int = 12, wrap: bool = True, selectable: bool = False) -> QLabel:
            label = QLabel(text)
            label.setObjectName(name)
            label.setWordWrap(wrap)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse if selectable else Qt.NoTextInteraction)
            f = QFont()
            f.setPointSize(size)
            f.setBold(bold)
            label.setFont(f)
            label.setStyleSheet(f"color: {color}; font-size: {size}px;")
            v.addWidget(label)
            return label

        channel = alert.sender_name or "Issuing authority not stated"
        area = alert.area_desc or "Affected area not stated"
        add_label(f"{channel}  ·  {area}", "alertAuthority", bold=True, color="#ffe4e4")
        meta_bits = [f"{alert.severity} severity", f"{alert.urgency} urgency", f"{alert.certainty} certainty"]
        add_label(" · ".join(bit for bit in meta_bits if not bit.startswith("Unknown")), "alertMeta", color="#e7b8bd", size=11)
        issued = format_local(alert.issued or alert.effective or alert.onset, tz, "%a %b %d, %I:%M %p %Z")
        expires = format_local(alert.expires or alert.ends, tz, "%a %b %d, %I:%M %p %Z")
        timing = f"Issued {issued}" if (alert.issued or alert.effective or alert.onset) else "Issue time not supplied"
        timing += f"  ·  Expires {expires}" if (alert.expires or alert.ends) else "  ·  No expiration time supplied"
        add_label(timing, "alertTiming", color="#f0d5d7", size=11)
        if alert.headline:
            add_label(alert.headline, "alertHeadline", bold=True, color="#fff0f0")
        if alert.message_type.lower() in {"update", "cancel"} or alert.references:
            add_label(f"Message type: {alert.message_type} (reference to an earlier alert).", "alertUpdate", color="#f0d5d7", size=11)
        add_label("ORIGINAL INSTRUCTION FROM THE ISSUING AUTHORITY", "alertInstructionLabel", bold=True, color="#ffc65a", size=10)

        instruction = alert.instruction.strip()
        if instruction:
            body = add_label(instruction, "alertBody", color="#fff3f3", size=12, selectable=True)
            body.setProperty("alertId", alert.source_id or alert.id)
            if len(instruction) > 220 or instruction.count("\n") > 4:
                # Put long official text inside its own scroll so Today stays compact.
                v.removeWidget(body)
                sc = QScrollArea()
                sc.setWidgetResizable(True)
                sc.setFrameShape(QFrame.NoFrame)
                sc.setMaximumHeight(118)
                sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
                sc.setStyleSheet("QScrollArea { background: transparent; border: none; }")
                sc.setWidget(body)
                v.addWidget(sc)
        else:
            add_label(
                "The issuing authority provided no instruction text with this alert. "
                "Follow weather.gov, NOAA Weather Radio and local officials.",
                "alertBody", color="#f0d5d7", size=11,
            )
        url = alert.url or feed.url
        if url:
            btn = QPushButton("Open official alert source ↗")
            btn.setProperty("role", "link")
            btn.setAccessibleName(f"Open official source for {alert.event}")
            btn.clicked.connect(lambda _=False, u=url: _safe_desktop_open(u))
            v.addWidget(btn, 0, Qt.AlignLeft)
        v.addWidget(HLine())
        return item

    # ---- next shift ---------------------------------------------------
    def _build_next_shift_card(self, snapshot: WeatherSnapshot) -> QWidget:
        card = Card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(5)
        sec = QLabel("NEXT SHIFT  ·  RAIN OR WIND  ·  NEXT 24 HOURS")
        sec.setObjectName("sectionTitle")
        lay.addWidget(sec)

        status = snapshot.forecast_status
        main = QLabel()
        main.setObjectName("nextShiftText")
        main.setWordWrap(True)
        main.setStyleSheet("font-size: 15px; font-weight: 650; color: #f3f7fb;")
        detail = QLabel()
        detail.setObjectName("nextShiftDetail")
        detail.setWordWrap(True)
        detail.setStyleSheet("color: #8fa4ba; font-size: 11px;")

        if status.state == "unavailable" or not snapshot.hourly:
            main.setText("Forecast unavailable — no shift can be computed")
            detail.setText(
                (status.detail or "The hourly forecast feed is unavailable.")
                + " MIST does not infer rain or wind changes without forecast periods."
            )
        else:
            shift = compute_next_shift(snapshot.hourly, snapshot.timezone or snapshot.location.timezone or "UTC")
            if shift:
                main.setText(shift)
                detail.setText(
                    "Compared with the last available hourly period inside the next 24 hours. "
                    "Missing hours are named and skipped, never treated as zero or dry."
                )
            else:
                main.setText("No marked rain or wind shift in the next 24 hours")
                detail.setText(
                    "MIST looks for a rain-chance rise of 15 points (or reaching 40%) or a wind/gust rise of 10 mph. "
                    "No such rise appears in the available upcoming periods."
                )
        lay.addWidget(main)
        lay.addWidget(detail)
        return card

    # ---- hourly timeline ---------------------------------------------
    def _build_hourly_card(self, snapshot: WeatherSnapshot) -> QWidget:
        card = Card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 12, 12)
        lay.setSpacing(7)

        top = QHBoxLayout()
        top.setSpacing(8)
        sec = QLabel("HOURLY TIMELINE")
        sec.setObjectName("sectionTitle")
        top.addWidget(sec)
        units = self._units()
        labels = _unit_labels(units)
        hint = QLabel(f"local time  ·  {labels['temperature']}  ·  rain chance  ·  wind {labels['wind']}")
        hint.setObjectName("small")
        top.addWidget(hint)
        top.addStretch(1)
        if self.state.highlight_period_keys:
            hp = Pill("LOWEST FORECAST RAIN CHANCE HIGHLIGHTED", "amber")
            hp.setObjectName("highlightPill")
            top.addWidget(hp)
        lay.addLayout(top)

        status = snapshot.forecast_status
        if status.state == "unavailable" or not snapshot.hourly:
            msg = QLabel(
                "Forecast unavailable — no hourly periods to show. "
                + (status.detail or "The NWS hourly forecast feed could not be retrieved.")
            )
            msg.setObjectName("hourlyUnavailable")
            msg.setWordWrap(True)
            msg.setStyleSheet("color: #ffe2ad; font-size: 12px;")
            lay.addWidget(msg)
            return card

        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        now = utcnow()
        periods = _visible_hourly(snapshot.hourly, tz, now)

        header = QLabel(f"{'DAY / HOUR':>10}  {'TEMP':>7}  {'RAIN':>5}   {'FORECAST':<24}  {'WIND':>8}")
        header.setObjectName("hourlyHeader")
        header.setFont(QFont(ROW_FONT_FAMILY, 9))
        header.setStyleSheet("color: #6f859b; font-size: 11px; font-weight: 600; padding: 0 8px;")
        lay.addWidget(header)

        self._hourly_scroll = QScrollArea()
        self._hourly_scroll.setObjectName("hourlyScroll")
        self._hourly_scroll.setWidgetResizable(True)
        self._hourly_scroll.setFrameShape(QFrame.NoFrame)
        self._hourly_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._hourly_scroll.setMinimumHeight(210)
        self._hourly_scroll.setMaximumHeight(332)
        holder = QWidget()
        holder.setObjectName("hourlyRows")
        rows_layout = QVBoxLayout(holder)
        rows_layout.setContentsMargins(0, 0, 2, 0)
        rows_layout.setSpacing(2)

        if not periods:
            empty = QLabel("No hourly periods fall in the timeline window.")
            empty.setObjectName("muted")
            rows_layout.addWidget(empty)

        for period in periods:
            key = iso_utc(period.start) or ""
            local = to_local(period.start, tz)
            day = local.strftime("%a") if local else "—"
            hour = local.strftime("%I %p").lstrip("0") if local else "—"
            temp = _fmt_temp(period.temperature_f, unit=units["temperature_unit"])
            rain = _fmt_pop(period.pop_percent)
            cond = (period.short_forecast or "—").strip()
            wind = _fmt_wind(period.wind_speed_mph, units["wind_unit"])
            if period.wind_gust_mph is not None:
                gust = _fmt_wind(period.wind_gust_mph, units["wind_unit"])
                wind += f" G{gust.rsplit(' ', 1)[0]}"
            text = f"{day + ' ' + hour:>10}  {temp:>7}  {rain:>5}   {cond[:24]:<24}  {wind:>8}"
            btn = QPushButton(text)
            btn.setObjectName("hourlyRow")
            btn.setProperty("role", "row")
            btn.setProperty("periodKey", key)
            btn.setProperty("popPercent", period.pop_percent)
            btn.setProperty("highlight", bool(key in self.state.highlight_period_keys))
            btn.setProperty("selected", bool(key == self.state.selected_period_key))
            btn.setFont(QFont(ROW_FONT_FAMILY, 9))
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setAccessibleName(
                f"{day} {hour}: {temp}, rain chance {rain}, {cond}, wind {wind}"
            )
            tip = (
                f"{format_local(period.start, tz, '%a %b %d, %I:%M %p %Z')}–{format_local(period.end, tz, '%I:%M %p %Z')}\n"
                f"Temperature {temp} · Rain chance "
                + ("missing from the feed (shown as —, not 0%)" if period.pop_percent is None else rain)
                + f" · Wind {wind}\n{cond}\nSource ID: {period.source_id or 'NWS hourly forecast'}"
            )
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, k=key: self.state.focus_period(k))
            _repolish(btn)
            self._row_map[key] = btn
            rows_layout.addWidget(btn)
        rows_layout.addStretch(1)
        self._hourly_scroll.setWidget(holder)
        lay.addWidget(self._hourly_scroll)

        if self.state.highlight_period_keys:
            note = QLabel(
                "Amber rows are the two periods with the lowest forecast rain chance. "
                "That is a probability, not a guarantee of dry conditions."
            )
            note.setObjectName("hourlyHighlightNote")
            note.setWordWrap(True)
            note.setStyleSheet("color: #d8b878; font-size: 11px;")
            lay.addWidget(note)
        return card

    def _scroll_to_selected(self) -> None:
        self._pending_scroll_key = getattr(self.state, "selected_period_key", "")
        self._scroll_timer.start(0)

    def _apply_pending_scroll(self) -> None:
        if self._hourly_scroll is None:
            return
        key = self._pending_scroll_key or getattr(self.state, "selected_period_key", "")
        btn = self._row_map.get(key)
        if btn is None:
            return
        # Centre the selected/highlighted row so both dry-window periods stay in view.
        bar = self._hourly_scroll.verticalScrollBar()
        viewport_h = self._hourly_scroll.viewport().height()
        target = int(btn.y() - max(24, (viewport_h - btn.height()) // 2))
        bar.setValue(max(0, target))

    def _on_period_focus(self, key: str) -> None:
        if not self._row_map:
            if self.state.snapshot is not None:
                self.refresh()
            return
        if key not in self._row_map and self.state.snapshot is not None:
            # Citation may reference a period outside the current row window.
            self.refresh()
            return
        for k, btn in self._row_map.items():
            sel = bool(k == key)
            if bool(btn.property("selected")) != sel:
                btn.setProperty("selected", sel)
                _repolish(btn)
        self._scroll_to_selected()

    def _on_ai_answer(self, _answer) -> None:
        """Model/navigation answers can change highlight or selected periods."""
        if not self._row_map:
            return
        for k, btn in self._row_map.items():
            hl = bool(k in self.state.highlight_period_keys)
            sel = bool(k == self.state.selected_period_key)
            changed = False
            if bool(btn.property("highlight")) != hl:
                btn.setProperty("highlight", hl)
                changed = True
            if bool(btn.property("selected")) != sel:
                btn.setProperty("selected", sel)
                changed = True
            if changed:
                _repolish(btn)
        self._scroll_to_selected()

    # ---- multi-day ----------------------------------------------------
    def _build_daily_card(self, snapshot: WeatherSnapshot) -> QWidget:
        card = Card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 12, 12)
        lay.setSpacing(7)
        top = QHBoxLayout()
        sec = QLabel("MULTI-DAY FORECAST")
        sec.setObjectName("sectionTitle")
        top.addWidget(sec)
        hint = QLabel("daytime periods  ·  local dates")
        hint.setObjectName("small")
        top.addWidget(hint)
        top.addStretch(1)
        lay.addLayout(top)

        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        units = self._units()
        days = [d for d in snapshot.daily if d.is_daytime][:7]
        if not days:
            msg = QLabel(
                "Multi-day forecast unavailable. "
                + (snapshot.forecast_status.detail or "The NWS daily forecast feed returned no daytime periods.")
            )
            msg.setObjectName("dailyUnavailable")
            msg.setWordWrap(True)
            msg.setStyleSheet("color: #ffe2ad; font-size: 12px;")
            lay.addWidget(msg)
            return card

        scroll = QScrollArea()
        scroll.setObjectName("dailyScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFixedHeight(190)
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 4, 4)
        row.setSpacing(9)
        temp_by_date: dict = {}
        for entry in snapshot.daily:
            local_entry = to_local(entry.start, tz)
            if entry.temperature_f is not None and local_entry is not None:
                temp_by_date.setdefault(local_entry.date(), []).append(float(entry.temperature_f))
        for day in days:
            mini = Card(alt=True)
            mini.setObjectName("dailyCard")
            mini.setProperty("dayName", day.name)
            mini.setFixedWidth(168)
            ml = QVBoxLayout(mini)
            ml.setContentsMargins(11, 9, 11, 9)
            ml.setSpacing(3)
            name = QLabel(day.name or format_local(day.start, tz, "%A"))
            name.setStyleSheet("font-size: 12px; font-weight: 700; color: #f3f7fb;")
            name.setWordWrap(True)
            date = QLabel(format_local(day.start, tz, "%a, %b %d"))
            date.setStyleSheet("color: #8fa4ba; font-size: 10px;")
            temp = QLabel(_fmt_temp(day.temperature_f, unit=units["temperature_unit"]))
            temp.setObjectName("dailyTemp")
            temp.setStyleSheet("font-size: 22px; font-weight: 600; color: #f3f7fb;")
            local_day = to_local(day.start, tz)
            day_temps = temp_by_date.get(local_day.date(), []) if local_day is not None else []
            if day.temperature_f is not None and not day_temps:
                day_temps = [float(day.temperature_f)]
            lo_t = min(day_temps) if len(day_temps) >= 2 else None
            hi_t = max(day_temps) if day_temps else day.temperature_f
            range_bar = TempRangeBar()
            range_bar.setObjectName("dailyTempRange")
            range_bar.set_range(lo_t, hi_t, day.temperature_f, units["temperature_unit"])
            if lo_t is not None and hi_t is not None:
                range_text = (f"Lo {_fmt_temp(lo_t, degree_only=True, unit=units['temperature_unit'])} · "
                              f"Hi {_fmt_temp(hi_t, degree_only=True, unit=units['temperature_unit'])}")
            elif hi_t is not None:
                range_text = f"Hi {_fmt_temp(hi_t, degree_only=True, unit=units['temperature_unit'])}"
            else:
                range_text = "Range unavailable"
            range_label = QLabel(range_text)
            range_label.setObjectName("dailyTempRangeLabel")
            range_label.setStyleSheet("color: #8fa4ba; font-size: 9px;")
            rain = QLabel("Rain chance " + _fmt_pop(day.pop_percent))
            rain.setStyleSheet("color: #b9cce0; font-size: 11px;")
            if units["wind_unit"] == "mph":
                wind_text = day.wind_speed_text or _fmt_wind(day.wind_speed_mph, "mph")
            else:
                wind_text = _fmt_wind(day.wind_speed_mph, units["wind_unit"])
            wind = QLabel("Wind " + (wind_text or "—"))
            wind.setStyleSheet("color: #8fa4ba; font-size: 10px;")
            short = QLabel(day.short_forecast or "—")
            short.setWordWrap(True)
            short.setStyleSheet("color: #c7d6e6; font-size: 10px;")
            ml.addWidget(name)
            ml.addWidget(date)
            ml.addWidget(temp)
            ml.addWidget(range_bar)
            ml.addWidget(range_label)
            ml.addWidget(rain)
            ml.addWidget(wind)
            ml.addWidget(short)
            detail_text = (day.detailed_forecast or day.short_forecast or "No detailed forecast text supplied.").strip()
            detail = QLabel(detail_text)
            detail.setObjectName("dailyDetail")
            detail.setWordWrap(True)
            detail.setStyleSheet("color: #b7c8d9; font-size: 10px;")
            detail.setVisible(False)
            toggle = QPushButton("Details ▾")
            toggle.setObjectName("dailyDetailsButton")
            toggle.setProperty("role", "link")
            toggle.setCheckable(True)
            toggle.setAccessibleName(f"Show details for {day.name or 'day'}")
            toggle.setToolTip(detailed_text if not day.detailed_forecast else day.detailed_forecast)
            def _toggle_day(checked: bool, d=detail, b=toggle) -> None:
                d.setVisible(bool(checked))
                b.setText("Hide details ▴" if checked else "Details ▾")
            toggle.toggled.connect(_toggle_day)
            ml.addWidget(detail)
            ml.addWidget(toggle, 0, Qt.AlignLeft)
            ml.addStretch(1)
            mini.setToolTip(day.detailed_forecast or day.short_forecast or day.name)
            row.addWidget(mini)
        row.addStretch(1)
        scroll.setWidget(holder)
        lay.addWidget(scroll)
        return card

    # ---- footer / freshness ------------------------------------------
    @staticmethod
    def _status_pill(state_name: str) -> tuple[str, str]:
        s = (state_name or "unavailable").lower()
        if s in {"fresh", "live"}:
            return "FRESH", "live"
        if s in {"sample"}:
            return "SAMPLE", "amber"
        if s in {"replay"}:
            return "REPLAY", "amber"
        if s in {"stale", "cached"}:
            return "STALE · CACHED", "amber"
        if s in {"loading"}:
            return "LOADING", "muted"
        return "UNAVAILABLE", "red"

    def _build_footer(self, snapshot: WeatherSnapshot, sample: bool) -> QWidget:
        card = Card(alt=True)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(6)

        sec = QLabel("DATA FRESHNESS  ·  EACH FEED IS INDEPENDENT")
        sec.setObjectName("sectionTitle")
        lay.addWidget(sec)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(3, 1)

        now = utcnow()
        fs: FeedStatus = snapshot.forecast_status
        os_: FeedStatus = snapshot.observation_status
        feed: AlertFeed | None = self.state.alerts

        rows: list[tuple[str, str, FeedStatus, str, str]] = []
        # key, label, status-like, age, detail
        rows.append((
            "forecast", "Forecast", fs.state,
            format_age(fs.fetched_at, now) if fs.fetched_at else "age unknown",
            fs.detail or "No forecast feed detail.",
        ))
        rows.append((
            "observation", "Observation", os_.state,
            format_age(os_.fetched_at, now) if os_.fetched_at else "age unknown",
            os_.detail or "No observation feed detail.",
        ))
        if feed is None:
            rows.append((
                "alerts", "Alerts", "unavailable", "age unknown",
                "Alert feed unavailable. This is not an all-clear.",
            ))
        else:
            pill_text, _tone = self._alerts_footer_state(feed)
            rows.append((
                "alerts", "Alerts", feed.state,
                format_age(feed.fetched_at, now) if feed.fetched_at else "age unknown",
                feed.detail or "No alert feed detail.",
            ))

        for r, (key, label, state_name, age, detail) in enumerate(rows):
            lab = QLabel(label)
            lab.setStyleSheet("color: #c4d4e4; font-size: 11px; font-weight: 600;")
            lab.setFixedWidth(84)
            grid.addWidget(lab, r, 0)

            if key == "alerts" and feed is not None:
                p_text, p_tone = self._alerts_footer_state(feed)
            else:
                p_text, p_tone = self._status_pill(state_name)
            pill = Pill(p_text, p_tone)
            pill.setObjectName(f"freshnessPill_{key}")
            pill.setMinimumWidth(88)
            grid.addWidget(pill, r, 1)

            age_lab = QLabel(age)
            age_lab.setObjectName(f"freshnessAge_{key}")
            age_lab.setStyleSheet("color: #8fa4ba; font-size: 11px;")
            age_lab.setFixedWidth(92)
            grid.addWidget(age_lab, r, 2)

            short = QLabel(_short_detail(detail))
            short.setObjectName(f"freshnessDetail_{key}")
            short.setWordWrap(True)
            short.setStyleSheet("color: #9fb3c7; font-size: 11px;")
            short.setToolTip(detail)
            grid.addWidget(short, r, 3)
        lay.addLayout(grid)
        lay.addWidget(HLine())

        tz = snapshot.timezone or snapshot.location.timezone or "UTC"
        local_fetch = to_local(snapshot.fetched_at or now, tz)
        fetch_text = (
            local_fetch.strftime("%a %b %d, %Y %I:%M %p %Z").replace(" 0", " ") if local_fetch else "unknown"
        )
        labels = _unit_labels(self._units())
        unit_text = f"{labels['temperature']}, {labels['wind']}, %, {labels['pressure']}, {labels['distance']}, {labels['precip']}"
        if sample:
            source_text = (
                "Sample source: MIST fixtures for the fictional Cedar Valley sample city. "
                "These values are not live weather and are not an official alert source. "
                f"Units: {unit_text}. Local timezone: {tz}. Loaded {fetch_text}."
            )
        else:
            source_text = (
                "Sources: NOAA National Weather Service (api.weather.gov) — NWS hourly forecast, multi-day forecast, "
                "latest station observation and active official alerts. "
                f"Units: {unit_text}. Local timezone: {tz}. Data retrieved {fetch_text}. "
                "MIST supplements official warning channels; it does not replace them. "
                "Missing values are shown as — and are never treated as zero."
            )
        if snapshot.mode == "cached" or self.state.offline:
            source_text += " Cached copies are labeled stale with their age."
        src = QLabel(source_text)
        src.setObjectName("sourceLine")
        src.setWordWrap(True)
        src.setStyleSheet("color: #7f95ab; font-size: 10px;")
        lay.addWidget(src)
        return card

    @staticmethod
    def _alerts_footer_state(feed: AlertFeed) -> tuple[str, str]:
        s = (feed.state or "unavailable").lower()
        if s == "active":
            n = len(feed.current_alerts())
            return (f"ACTIVE · {n}", "red") if n else ("FEED UNAVAILABLE", "amber")
        if s == "none":
            return "NONE RETURNED", "muted"
        if s == "sample":
            return "SAMPLE · NOT CHECKED", "blue"
        if s == "replay":
            return "REPLAY · NOT CURRENT", "amber"
        return "UNAVAILABLE", "amber"


__all__ = ["TodayWorkspace", "compute_next_shift"]
