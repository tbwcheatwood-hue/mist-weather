"""Today workspace: a ten-second forecast with honest states and sources.

The widget rebuilds its body from ``AppState`` on every meaningful state change.
That costs a few milliseconds and guarantees that a previous location's data can
never remain on screen while a new location loads. Alerts are always rendered,
with or without the AI desk.
"""
from __future__ import annotations

from datetime import datetime, time as dtime, timedelta

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..contracts import (
    AlertFeed,
    DailyPeriod,
    FeedStatus,
    HourlyPeriod,
    Observation,
    OfficialAlert,
    WeatherSnapshot,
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
from .theme import AMBER, MUTED, role
from .widgets import Card, HLine, Pill

ROW_FONT_FAMILY = "DejaVu Sans Mono"


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------
def _fmt_temp(value: float | None, *, degree_only: bool = False) -> str:
    if value is None:
        return "—"
    unit = "°" if degree_only else "°F"
    return f"{value:.0f}{unit}"


def _fmt_pop(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:g}%"


def _fmt_wind(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.0f} mph"


def _hour_label(dt: datetime, tz_name: str, reference_date=None) -> str:
    local = to_local(dt, tz_name)
    if local is None:
        return "—"
    hour = local.strftime("%I %p").lstrip("0")
    if reference_date is not None and local.date() != reference_date:
        hour = f"{local.strftime('%a')} {hour}"
    return hour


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


def _observation_metric_rows(obs: Observation, tz_name: str, now: datetime) -> list[tuple[str, str, str]]:
    """(label, value, note) rows. Missing values are an em dash, never zero."""
    rows: list[tuple[str, str, str]] = [
        ("WIND", _fmt_wind(obs.wind_speed_mph), ""),
    ]
    if obs.wind_gust_mph is not None:
        rows.append(("GUSTS", _fmt_wind(obs.wind_gust_mph), ""))
    rows.extend([
        ("HUMIDITY", "—" if obs.humidity_percent is None else f"{obs.humidity_percent:.0f}%", ""),
        ("PRESSURE", "—" if obs.pressure_inhg is None else f"{obs.pressure_inhg:.2f} inHg", ""),
        ("VISIBILITY", "—" if obs.visibility_mi is None else f"{obs.visibility_mi:.1f} mi", ""),
        ("DEW POINT", _fmt_temp(obs.dewpoint_f), ""),
    ])
    if obs.feels_like_f is not None:
        rows.append(("FEELS LIKE", _fmt_temp(obs.feels_like_f), obs.feels_like_basis or "Provided"))
    return rows


# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
class TodayWorkspace(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._row_map: dict[str, QPushButton] = {}
        self._hourly_scroll: QScrollArea | None = None
        self._last_place_id: str | None = None
        self.setObjectName("todayWorkspace")
        self.setMinimumWidth(640)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 16, 22, 10)
        root.setSpacing(12)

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
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        h.addLayout(title_col)
        h.addStretch(1)

        loc_label = QLabel("LOCATION")
        loc_label.setObjectName("small")
        h.addWidget(loc_label)

        self.place_combo = QComboBox()
        self.place_combo.setObjectName("placeCombo")
        self.place_combo.setMinimumWidth(250)
        self.place_combo.setAccessibleName("Choose location")
        self.place_combo.setToolTip("Choose a real U.S. city for live NWS data, or the clearly labeled sample city.")
        h.addWidget(self.place_combo)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setObjectName("refreshButton")
        self.refresh_btn.setProperty("role", "ghost")
        self.refresh_btn.setToolTip("Refresh forecast, observation and official alerts")
        self.refresh_btn.setAccessibleName("Refresh weather")
        h.addWidget(self.refresh_btn)

        self.mode_pill = Pill("LOADING", "muted")
        self.mode_pill.setObjectName("modePill")
        h.addWidget(self.mode_pill)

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

        self._populate_places()
        self._update_header()
        self._rebuild()

    # ---- public refresh hooks ----------------------------------------
    def refresh(self) -> None:
        """Rebuild header and body from the current state."""
        self._populate_places()
        self._update_header()
        self._rebuild()

    # ---- header -------------------------------------------------------
    def _populate_places(self) -> None:
        combo = self.place_combo
        combo.blockSignals(True)
        combo.clear()
        wanted_index = -1
        for i, place in enumerate(self.state.places):
            if getattr(place, "sample", False) or getattr(place, "kind", "") == "sample":
                text = f"Sample: {place.name} (fixture data)"
                tip = "Fictional sample city. Fixture data only; not live weather and not an official alert check."
            else:
                text = place.label
                tip = f"{place.label} — live NWS forecast, station observation and official alerts"
            combo.addItem(text, place.id)
            combo.setItemData(i, tip, Qt.ToolTipRole)
            if place.id == self.state.place.id:
                wanted_index = i
        if wanted_index < 0:
            combo.addItem(self.state.place.label, self.state.place.id)
            wanted_index = combo.count() - 1
        combo.setCurrentIndex(wanted_index)
        combo.blockSignals(False)

    def _on_place_changed(self, index: int) -> None:
        if index < 0:
            return
        place_id = self.place_combo.itemData(index)
        place = next((p for p in self.state.places if p.id == place_id), None)
        if place is not None and place.id != self.state.place.id:
            # State clears the old snapshot synchronously and emits snapshotChanged.
            self.state.load_place(place)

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
        if mode == "LIVE":
            self.mode_pill.set_state("LIVE", "live")
        elif mode == "SAMPLE DATA":
            self.mode_pill.set_state("SAMPLE DATA", "amber")
        elif mode == "CACHED":
            self.mode_pill.set_state("CACHED · STALE", "amber")
        elif mode == "LOADING":
            self.mode_pill.set_state("LOADING", "muted")
        elif mode == "ERROR":
            self.mode_pill.set_state("ERROR", "red")
        else:
            self.mode_pill.set_state("NO DATA", "muted")

    def _on_settings_changed(self) -> None:
        self.refresh()

    # ---- body rebuild -------------------------------------------------
    def _clear_body(self) -> None:
        self._row_map = {}
        self._hourly_scroll = None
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
            if self.state.weather_loading:
                self._build_empty_state(
                    f"Loading {self.state.place.label}…",
                    "Fetching the NWS forecast, the nearest station observation and official alerts. "
                    "No previous location’s data is shown.",
                    loading=True,
                )
            elif self.state.weather_error:
                self._build_empty_state(
                    f"Could not load {self.state.place.label}",
                    f"{self.state.weather_error} No previous location’s data is shown. "
                    "Check your connection or try the labeled sample city.",
                    loading=False,
                )
            else:
                self._build_empty_state(
                    f"No weather loaded for {self.state.place.label}",
                    "Choose Refresh to request NWS data, or choose the clearly labeled sample city for an offline tour.",
                    loading=False,
                )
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

        sample = bool(getattr(snapshot.location, "sample", False) or snapshot.mode == "sample")
        if sample:
            v.addWidget(self._build_sample_banner(snapshot))

        columns = QHBoxLayout()
        columns.setSpacing(16)
        columns.setAlignment(Qt.AlignTop)

        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self._build_current_card(snapshot, sample))
        left_wrap = QWidget()
        left_wrap.setLayout(left)
        left_wrap.setFixedWidth(318)
        columns.addWidget(left_wrap, 0, Qt.AlignTop)

        right = QVBoxLayout()
        right.setSpacing(12)
        right.addWidget(self._build_alerts_card())
        right.addWidget(self._build_next_shift_card(snapshot))
        right.addWidget(self._build_hourly_card(snapshot))
        right.addWidget(self._build_daily_card(snapshot))
        right_wrap = QWidget()
        right_wrap.setLayout(right)
        right_wrap.setMinimumWidth(360)
        columns.addWidget(right_wrap, 1)

        v.addLayout(columns)
        v.addWidget(self._build_footer(snapshot, sample))
        scroll.setWidget(content)
        self.body_layout.addWidget(scroll)

        if self.state.selected_period_key in self._row_map:
            QTimer.singleShot(0, self._scroll_to_selected)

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
            sample_place = next((p for p in self.state.places if getattr(p, "sample", False)), None)
            if sample_place is not None and sample_place.id != self.state.place.id:
                sample_btn = QPushButton(f"Open sample: {sample_place.name}")
                sample_btn.setProperty("role", "ghost")
                sample_btn.clicked.connect(lambda _=False, p=sample_place: self.state.load_place(p))
                row.addWidget(sample_btn)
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
        temp_label = QLabel(_fmt_temp(obs.temperature_f if obs_available and obs else None, degree_only=True))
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
            station = QLabel(f"Station {obs.station_id} · {obs.station_name}")
            station.setObjectName("stationLine")
            station.setStyleSheet("color: #c9d7e5; font-size: 12px;")
            station.setWordWrap(True)
            lay.addWidget(station)
            if obs_status.state == "stale":
                stale_pill = Pill("CACHED OBSERVATION · STALE", "amber")
                stale_pill.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
                lay.addWidget(stale_pill, 0, Qt.AlignLeft)
            lay.addWidget(HLine())

            grid = QGridLayout()
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(10)
            metrics = _observation_metric_rows(obs, tz, now)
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
        hint = QLabel("local time  ·  °F  ·  rain chance  ·  wind")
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
            temp = _fmt_temp(period.temperature_f)
            rain = _fmt_pop(period.pop_percent)
            cond = (period.short_forecast or "—").strip()
            wind = _fmt_wind(period.wind_speed_mph)
            if period.wind_gust_mph is not None:
                wind += f" G{period.wind_gust_mph:.0f}"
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
        if self._hourly_scroll is None:
            return
        key = self.state.selected_period_key
        btn = self._row_map.get(key)
        if btn is not None:
            # Centre the selected/highlighted row so both dry-window periods stay in view.
            bar = self._hourly_scroll.verticalScrollBar()
            viewport_h = self._hourly_scroll.viewport().height()
            target = int(btn.y() - max(24, (viewport_h - btn.height()) // 2))
            QTimer.singleShot(0, lambda v=max(0, target): bar.setValue(v))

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
        QTimer.singleShot(0, self._scroll_to_selected)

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
        QTimer.singleShot(0, self._scroll_to_selected)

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
        scroll.setFixedHeight(152)
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 4, 4)
        row.setSpacing(9)
        for day in days:
            mini = Card(alt=True)
            mini.setObjectName("dailyCard")
            mini.setProperty("dayName", day.name)
            mini.setFixedWidth(148)
            ml = QVBoxLayout(mini)
            ml.setContentsMargins(11, 9, 11, 9)
            ml.setSpacing(3)
            name = QLabel(day.name or format_local(day.start, tz, "%A"))
            name.setStyleSheet("font-size: 12px; font-weight: 700; color: #f3f7fb;")
            name.setWordWrap(True)
            date = QLabel(format_local(day.start, tz, "%a, %b %d"))
            date.setStyleSheet("color: #8fa4ba; font-size: 10px;")
            temp = QLabel(_fmt_temp(day.temperature_f))
            temp.setObjectName("dailyTemp")
            temp.setStyleSheet("font-size: 22px; font-weight: 600; color: #f3f7fb;")
            rain = QLabel("Rain chance " + _fmt_pop(day.pop_percent))
            rain.setStyleSheet("color: #b9cce0; font-size: 11px;")
            wind_text = day.wind_speed_text or _fmt_wind(day.wind_speed_mph)
            wind = QLabel("Wind " + (wind_text or "—"))
            wind.setStyleSheet("color: #8fa4ba; font-size: 10px;")
            short = QLabel(day.short_forecast or "—")
            short.setWordWrap(True)
            short.setStyleSheet("color: #c7d6e6; font-size: 10px;")
            ml.addWidget(name)
            ml.addWidget(date)
            ml.addWidget(temp)
            ml.addWidget(rain)
            ml.addWidget(wind)
            ml.addWidget(short)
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
        if sample:
            source_text = (
                "Sample source: MIST fixtures for the fictional Cedar Valley sample city. "
                "These values are not live weather and are not an official alert source. "
                f"Units: °F, mph, %, inHg, mi. Local timezone: {tz}. Loaded {fetch_text}."
            )
        else:
            source_text = (
                "Sources: NOAA National Weather Service (api.weather.gov) — NWS hourly forecast, multi-day forecast, "
                "latest station observation and active official alerts. "
                f"Units: °F, mph, %, inHg, mi. Local timezone: {tz}. Data retrieved {fetch_text}. "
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
