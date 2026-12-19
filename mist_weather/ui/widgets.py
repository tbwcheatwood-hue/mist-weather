"""Shared native widgets: brand mark, pills, shared timeline cursor."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QSizePolicy, QWidget

from ..contracts import AppMode
from ..util import get_zone, to_local, to_utc, utcnow

from .theme import AMBER, AMBER_DIM, BORDER, DIM, GRAPHITE, INK_NAVY, MUTED, PANEL_ALT, RED, TEXT, tone


def _icon_candidates() -> list[Path]:
    root = Path(__file__).resolve().parents[2]
    pkg = Path(__file__).resolve().parents[1]
    return [pkg / "assets" / "mist-icon.svg", root / "assets" / "mist-icon.svg"]


def logo_pixmap(size: int = 40) -> QPixmap:
    for path in _icon_candidates():
        if path.exists():
            renderer = QSvgRenderer(str(path))
            if renderer.isValid():
                pm = QPixmap(size, size)
                pm.fill(Qt.transparent)
                p = QPainter(pm)
                p.setRenderHint(QPainter.Antialiasing, True)
                renderer.render(p, QRectF(0, 0, size, size))
                p.end()
                return pm
    # Painted fallback so the mark never disappears.
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setBrush(QColor("#0d1a29"))
    p.setPen(QPen(QColor("#243b54"), max(1.0, size * 0.03)))
    p.drawRoundedRect(QRectF(1, 1, size - 2, size - 2), size * 0.22, size * 0.22)
    c = QPointF(size * 0.52, size * 0.55)
    p.setPen(QPen(QColor(255, 198, 90, 110), max(1.0, size * 0.03)))
    p.setBrush(Qt.NoBrush)
    for r in (0.16, 0.28, 0.40):
        p.drawEllipse(c, size * r, size * r)
    p.setBrush(QColor(255, 198, 90, 110))
    p.setPen(Qt.NoPen)
    p.drawPie(QRectF(c.x() - size * 0.4, c.y() - size * 0.4, size * 0.8, size * 0.8), 90 * 16, -50 * 16)
    p.setBrush(QColor(244, 248, 252))
    p.drawEllipse(QPointF(size * 0.36, size * 0.63), size * 0.13, size * 0.13)
    p.drawEllipse(QPointF(size * 0.50, size * 0.56), size * 0.17, size * 0.17)
    p.drawEllipse(QPointF(size * 0.65, size * 0.63), size * 0.14, size * 0.14)
    p.setBrush(QColor(AMBER))
    p.drawEllipse(c, size * 0.045, size * 0.045)
    p.end()
    return pm


class BrandMark(QWidget):
    def __init__(self, size: int = 40, parent=None):
        super().__init__(parent)
        self._pixmap = logo_pixmap(size)
        self.setFixedSize(size, size)
        self.setAccessibleName("MIST — Meteorological Insight and Sky Tracking")

    def paintEvent(self, event):
        p = QPainter(self)
        p.drawPixmap(0, 0, self._pixmap)
        p.end()


class Pill(QLabel):
    def __init__(self, text: str = "", tone_name: str = "muted", parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setProperty("tone", tone_name)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)

    def set_tone(self, value: str) -> None:
        tone(self, value)

    def set_state(self, text: str, value: str) -> None:
        self.setText(text)
        self.set_tone(value)


class Card(QFrame):
    def __init__(self, parent=None, *, alt: bool = False):
        super().__init__(parent)
        self.setObjectName("cardAlt" if alt else "card")


class HLine(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("splitLine")
        self.setFixedHeight(1)


class TimelineBar(QWidget):
    """Shared radar replay timeline. Click or drag to select any slot, gaps included."""

    frameRequested = Signal(int)

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.setMinimumHeight(82)
        self.setMaximumHeight(92)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Shared radar replay timeline")
        self.setAccessibleDescription("Use Left and Right arrows to step through scans. Missing slots are marked gap.")
        self.setToolTip("Shared time cursor: click a tick to select that scan. Gaps are real missing slots, not new observations.")
        state.cursorChanged.connect(self.update)

    def _positions(self) -> list[QPointF]:
        frames = self.state.cursor.frames
        if not frames:
            return []
        left, right, y = 34.0, self.width() - 34.0, 44.0
        if len(frames) == 1:
            return [QPointF((left + right) / 2, y)]
        return [QPointF(left + i * (right - left) / (len(frames) - 1), y) for i in range(len(frames))]

    def index_at(self, x: float) -> int:
        pts = self._positions()
        if not pts:
            return -1
        return min(range(len(pts)), key=lambda i: abs(pts[i].x() - x))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            idx = self.index_at(event.position().x())
            if idx >= 0:
                self.frameRequested.emit(idx)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            idx = self.index_at(event.position().x())
            if idx >= 0 and idx != self.state.cursor.index:
                self.frameRequested.emit(idx)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def keyPressEvent(self, event):
        frames = self.state.cursor.frames
        if frames and event.key() == Qt.Key_Left:
            self.frameRequested.emit(max(0, self.state.cursor.index - 1))
            return
        if frames and event.key() == Qt.Key_Right:
            self.frameRequested.emit(min(len(frames) - 1, self.state.cursor.index + 1))
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        frames = self.state.cursor.frames
        idx = self.state.cursor.index
        pts = self._positions()

        f = QFont("DejaVu Sans", 7)
        f.setBold(True)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 1.0)
        cur_missing = 0 <= idx < len(frames) and frames[idx].missing
        p.setFont(f)
        p.setPen(QColor(MUTED))
        p.drawText(10, 20, "SHARED TIME CURSOR")
        if cur_missing:
            p.setPen(QColor("#ffb3b3"))
            p.drawText(QRectF(0, 8, w - 12, 18), Qt.AlignRight | Qt.AlignVCenter, "MISSING SLOT  ·  NO OBSERVATION DISPLAYED")
        else:
            p.setPen(QColor(AMBER))
            p.drawText(QRectF(0, 8, w - 12, 18), Qt.AlignRight | Qt.AlignVCenter, "HISTORICAL REPLAY  ·  UTC")

        if not frames or not pts:
            p.setPen(QColor(DIM))
            p.drawText(self.rect(), Qt.AlignCenter, "No replay frames loaded")
            p.end()
            return

        x0, x1, y = 34.0, w - 34.0, 44.0
        p.setPen(QPen(QColor(BORDER), 3.0, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(x0, y), QPointF(x1, y))
        if 0 <= idx < len(pts):
            p.setPen(QPen(QColor(AMBER), 2.2, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(x0, y), QPointF(pts[idx].x(), y))

        # Fine minute ticks give the bar a clock-like rhythm without implying data.
        p.setPen(QPen(QColor(30, 46, 64), 1.0))
        for i in range(41):
            xx = x0 + i * (x1 - x0) / 40.0
            p.drawLine(QPointF(xx, y + 7), QPointF(xx, y + (11 if i % 5 == 0 else 9)))

        small = QFont("DejaVu Sans", 8)
        for i, (frame, pt) in enumerate(zip(frames, pts)):
            selected = i == idx
            if frame.missing:
                # Hollow diamond for an explicit missing slot, never a filled data marker.
                p.save()
                p.translate(pt)
                p.rotate(45)
                p.setBrush(QColor(INK_NAVY))
                p.setPen(QPen(QColor(RED if selected else "#8a6b6e"), 1.8, Qt.DashLine))
                p.drawRect(QRectF(-5.0, -5.0, 10.0, 10.0))
                p.restore()
            else:
                p.setPen(QPen(QColor(AMBER if selected else "#57728e"), 1.8))
                p.setBrush(QColor(AMBER if selected else GRAPHITE))
                p.drawEllipse(pt, 6.2 if selected else 4.4, 6.2 if selected else 4.4)
                if selected:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(INK_NAVY))
                    p.drawEllipse(pt, 2.2, 2.2)
            label = frame.label.replace(" UTC", "")[:5] if frame.label else frame.frame_id[-6:]
            fnt = QFont("DejaVu Sans", 8 if selected else 7)
            fnt.setBold(selected)
            p.setFont(fnt)
            p.setPen(QColor(AMBER if selected else (RED if frame.missing else MUTED)))
            cap = "gap" if frame.missing else label
            p.drawText(QRectF(pt.x() - 32, 60, 64, 16), Qt.AlignHCenter | Qt.AlignVCenter, cap)
            if selected and frame.time is not None:
                # Thin amber accent under the selected local slot.
                p.fillRect(QRectF(pt.x() - 8, 76, 16, 2), QColor(AMBER))

        p.end()



# ---------------------------------------------------------------------------
# Custom QPainter dataviz widgets for Today (no embedded web view)
# ---------------------------------------------------------------------------
_CARDINAL_DEG = {"N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5, "E": 90.0, "ESE": 112.5,
                 "SE": 135.0, "SSE": 157.5, "S": 180.0, "SSW": 202.5, "SW": 225.0,
                 "WSW": 247.5, "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5}


def parse_wind_direction(value) -> float | None:
    """Accept a numeric bearing or a compass text token such as 'NW' or 'NW 10 mph'."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        deg = float(value)
        return deg % 360.0
    text = str(value).strip().upper()
    if not text:
        return None
    for token in text.replace("/", " ").replace(",", " ").split():
        if token in _CARDINAL_DEG:
            return _CARDINAL_DEG[token]
    return None


class CompassWidget(QWidget):
    """Small wind-direction compass. Shows an em dash when direction is not supplied."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.direction_deg: float | None = None
        self.speed_mph: float | None = None
        self.gust_mph: float | None = None
        self.setFixedSize(72, 72)
        self.setAccessibleName("Wind direction compass")
        self.setToolTip("Wind direction has not been reported by the station feed.")
        self.setStyleSheet("background: transparent;")

    def set_wind(self, direction_deg=None, speed_mph=None, gust_mph=None, wind_unit: str = "mph") -> None:
        wind_unit = "km/h" if wind_unit == "kmh" else ("m/s" if wind_unit == "ms" else "mph")
        factor = {"mph": 1.0, "km/h": 1.609344, "m/s": 0.44704}[wind_unit]
        if direction_deg is None:
            self.direction_deg = None
        elif isinstance(direction_deg, str):
            self.direction_deg = parse_wind_direction(direction_deg)
        else:
            self.direction_deg = float(direction_deg) % 360.0
        self.speed_mph = speed_mph
        self.gust_mph = gust_mph
        if self.direction_deg is None:
            self.setToolTip("Wind direction not supplied by the station feed — shown as —.")
            self.setAccessibleDescription("Wind direction not reported.")
        else:
            names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
            card = names[int((self.direction_deg + 11.25) // 22.5) % 16]
            bits = [f"Wind from {card} ({self.direction_deg:.0f}°)"]
            if speed_mph is not None:
                bits.append(f"{float(speed_mph) * factor:.0f} {wind_unit}")
            if gust_mph is not None:
                bits.append(f"gust {float(gust_mph) * factor:.0f} {wind_unit}")
            text = " · ".join(bits)
            self.setToolTip(text)
            self.setAccessibleDescription(text)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        r = min(w, h) / 2.0 - 6.0
        p.setPen(QPen(QColor(BORDER), 1.4))
        p.setBrush(QColor(PANEL_ALT))
        p.drawEllipse(QPointF(cx, cy), r, r)
        f = QFont("DejaVu Sans", 6)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(MUTED))
        for label, ang in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
            rad = math.radians(ang - 90)
            tx = cx + math.cos(rad) * (r - 7)
            ty = cy + math.sin(rad) * (r - 7)
            p.drawText(QRectF(tx - 7, ty - 6, 14, 12), Qt.AlignCenter, label)
        p.setPen(QPen(QColor(45, 68, 92), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), r * 0.62, r * 0.62)
        if self.direction_deg is None:
            p.setPen(QColor(MUTED))
            p.setFont(QFont("DejaVu Sans", 10))
            p.drawText(self.rect(), Qt.AlignCenter, "—")
            p.end()
            return
        # Meteorological convention: direction is where wind comes FROM.
        rad = math.radians(self.direction_deg)
        # Arrow points toward the centre from the source bearing.
        tip = QPointF(cx - math.sin(rad) * r * 0.52, cy + math.cos(rad) * r * 0.52)
        tail = QPointF(cx + math.sin(rad) * r * 0.52, cy - math.cos(rad) * r * 0.52)
        p.setPen(QPen(QColor(AMBER), 2.4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(tail, tip)
        # Arrowhead at the downwind end (tip = where wind blows toward? draw both ends clearly)
        side = math.radians(self.direction_deg + 90)
        back = math.radians(self.direction_deg)
        ah = r * 0.20
        head = tail  # arrowhead on the source end marks where wind comes from
        b1 = QPointF(head.x() - math.sin(back) * ah + math.sin(side) * ah * 0.55,
                     head.y() + math.cos(back) * ah - math.cos(side) * ah * 0.55)
        b2 = QPointF(head.x() - math.sin(back) * ah - math.sin(side) * ah * 0.55,
                     head.y() + math.cos(back) * ah + math.cos(side) * ah * 0.55)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(AMBER))
        p.drawPolygon(QPolygonF([head, b1, b2]))
        p.setBrush(QColor(INK_NAVY))
        p.setPen(QPen(QColor(AMBER), 1.2))
        p.drawEllipse(QPointF(cx, cy), 2.6, 2.6)
        p.end()


def _parse_iso_dt(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return to_utc(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


class SunProgressBar(QWidget):
    """Thin sunrise/sunset progress track. No progress is drawn without both times."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sunrise: datetime | None = None
        self.sunset: datetime | None = None
        self.now: datetime | None = None
        self.fraction: float | None = None
        self.is_daytime: bool | None = None
        self.setFixedHeight(16)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("Sunrise and sunset progress")
        self.setToolTip("Sunrise and sunset times are not available.")

    def set_times(self, sunrise, sunset, now=None) -> None:
        self.sunrise = _parse_iso_dt(sunrise)
        self.sunset = _parse_iso_dt(sunset)
        self.now = to_utc(now) if now is not None else utcnow()
        self.fraction = None
        self.is_daytime = None
        if self.sunrise and self.sunset and self.sunset > self.sunrise:
            span = (self.sunset - self.sunrise).total_seconds()
            elapsed = (self.now - self.sunrise).total_seconds()
            self.is_daytime = 0 <= elapsed <= span
            self.fraction = max(0.0, min(1.0, elapsed / span))
            state_text = "Daylight in progress" if self.is_daytime else (
                "Before sunrise" if elapsed < 0 else "After sunset"
            )
            self.setToolTip(
                f"{state_text}: sunrise {self.sunrise.strftime('%H:%M UTC')}, sunset {self.sunset.strftime('%H:%M UTC')}"
            )
            self.setAccessibleDescription(self.toolTip())
        else:
            self.setToolTip("Sunrise or sunset time missing — progress not shown.")
            self.setAccessibleDescription("Sunrise or sunset time missing.")
        self.update()

    def status_text(self) -> str:
        if self.sunrise is None or self.sunset is None:
            return "Sunrise / sunset not available"
        if self.is_daytime is None:
            return "Daylight progress unavailable"
        if self.is_daytime:
            return f"Daylight {self.fraction * 100:.0f}% elapsed"
        return "Before sunrise" if self.now and self.now < self.sunrise else "After sunset"

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        y = h / 2.0
        track = QRectF(2, y - 2.0, max(1, w - 4), 4.0)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(BORDER))
        p.drawRoundedRect(track, 2.0, 2.0)
        if self.fraction is not None:
            fill_w = max(2.0, (w - 4) * self.fraction)
            p.setBrush(QColor(AMBER if self.is_daytime else MUTED))
            p.drawRoundedRect(QRectF(2, y - 2.0, fill_w, 4.0), 2.0, 2.0)
            p.setBrush(QColor(INK_NAVY))
            p.setPen(QPen(QColor(AMBER), 1.4))
            p.drawEllipse(QPointF(2 + fill_w, y), 4.0, 4.0)
        p.end()


class ForecastCurveWidget(QWidget):
    """48-hour temperature curve + precipitation-probability series with real gaps."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.timezone_name = "UTC"
        self.temperature_unit = "F"
        self.periods: list = []
        self.highlight_keys: set[str] = set()
        self.selected_key = ""
        self.missing_temp_count = 0
        self.missing_pop_count = 0
        self.setMinimumHeight(188)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("48-hour temperature and precipitation probability chart")
        self.setToolTip("Forecast chart. Missing temperature or rain chance is drawn as a gap, never zero.")

    def set_periods(self, periods, timezone_name: str = "UTC", *, highlight_keys=None, selected_key: str = "",
                    temperature_unit: str = "F") -> None:
        ordered = sorted(periods or [], key=lambda p: to_utc(p.start))
        self.periods = ordered[:48]
        self.timezone_name = timezone_name or "UTC"
        self.temperature_unit = "C" if str(temperature_unit).upper() == "C" else "F"
        self.highlight_keys = set(highlight_keys or set())
        self.selected_key = selected_key or ""
        self.missing_temp_count = sum(1 for p in self.periods if p.temperature_f is None)
        self.missing_pop_count = sum(1 for p in self.periods if p.pop_percent is None)
        self.setAccessibleDescription(
            f"{len(self.periods)} hourly periods; {self.missing_temp_count} temperature and "
            f"{self.missing_pop_count} rain-chance values missing."
        )
        self.update()

    def period_count(self) -> int:
        return len(self.periods)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        f = QFont("DejaVu Sans", 7)
        p.setFont(f)
        if not self.periods:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "No hourly forecast data to chart")
            p.end()
            return
        left, right, top, bottom = 36.0, 34.0, 14.0, 24.0
        pw, ph = max(10.0, w - left - right), max(10.0, h - top - bottom)

        def t_disp(value_f: float) -> float:
            return (float(value_f) - 32.0) * 5.0 / 9.0 if self.temperature_unit == "C" else float(value_f)

        temp_label = "°C" if self.temperature_unit == "C" else "°F"
        temps = [t_disp(p.temperature_f) for p in self.periods if p.temperature_f is not None]
        if temps:
            t_lo, t_hi = min(temps), max(temps)
            if t_hi - t_lo < 8:
                mid = (t_hi + t_lo) / 2.0
                t_lo, t_hi = mid - 4.0, mid + 4.0
            t_lo = math.floor(t_lo / 5.0) * 5.0
            t_hi = math.ceil(t_hi / 5.0) * 5.0
        else:
            t_lo, t_hi = 0.0, 100.0

        def x_at(i: int) -> float:
            if len(self.periods) == 1:
                return left + pw / 2.0
            return left + i * pw / (len(self.periods) - 1)

        def y_temp(t: float) -> float:
            return top + ph * (1.0 - (t - t_lo) / (t_hi - t_lo))

        def y_pop(pop: float) -> float:
            return top + ph * (1.0 - max(0.0, min(100.0, pop)) / 100.0)

        # Plot frame and grid
        p.setPen(QPen(QColor(BORDER), 1.0))
        p.setBrush(QColor("#08131f"))
        p.drawRoundedRect(QRectF(left, top, pw, ph), 6, 6)
        p.setFont(QFont("DejaVu Sans", 6))
        for k in range(1, 4):
            gy = top + ph * k / 4.0
            p.setPen(QPen(QColor("#15273a"), 1.0))
            p.drawLine(QPointF(left, gy), QPointF(left + pw, gy))
        # Temperature y labels (left) and Pop y labels (right)
        p.setPen(QColor(MUTED))
        for k in range(3):
            val = t_hi - (t_hi - t_lo) * k / 2.0
            gy = top + ph * k / 2.0
            p.drawText(QRectF(0, gy - 6, left - 5, 12), Qt.AlignRight | Qt.AlignVCenter, f"{val:.0f}°")
        p.setPen(QColor("#7da9d6"))
        for pop in (100, 50, 0):
            gy = y_pop(pop)
            p.drawText(QRectF(left + pw + 4, gy - 6, right - 4, 12), Qt.AlignLeft | Qt.AlignVCenter, f"{pop}%")

        # Highlight periods as translucent amber bands.
        for i, period in enumerate(self.periods):
            key = period.start.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
            if key in self.highlight_keys:
                x0 = x_at(i) - (pw / max(1, len(self.periods) - 1)) / 2.0
                band_w = pw / max(1, len(self.periods) - 1)
                p.fillRect(QRectF(max(left, x0), top + 1, min(band_w, left + pw - max(left, x0)), ph - 2), QColor(255, 198, 90, 34))
            if key == self.selected_key:
                p.setPen(QPen(QColor(AMBER), 1.2, Qt.DashLine))
                p.drawLine(QPointF(x_at(i), top), QPointF(x_at(i), top + ph))

        # Precipitation probability as thin blue step/line with gaps.
        pop_path = QPainterPath()
        pen_down = False
        for i, period in enumerate(self.periods):
            if period.pop_percent is None:
                pen_down = False
                continue
            pt = QPointF(x_at(i), y_pop(float(period.pop_percent)))
            if pen_down:
                pop_path.lineTo(pt)
            else:
                pop_path.moveTo(pt)
                pen_down = True
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#5aa9e6"), 1.7))
        p.drawPath(pop_path)
        p.setBrush(QColor(90, 169, 230, 170))
        p.setPen(Qt.NoPen)
        for i, period in enumerate(self.periods):
            if period.pop_percent is not None:
                pt = QPointF(x_at(i), y_pop(float(period.pop_percent)))
                p.drawEllipse(pt, 2.0, 2.0)

        # Temperature curve, broken at missing values.
        temp_path = QPainterPath()
        pen_down = False
        for i, period in enumerate(self.periods):
            if period.temperature_f is None:
                pen_down = False
                continue
            pt = QPointF(x_at(i), y_temp(t_disp(period.temperature_f)))
            if pen_down:
                temp_path.lineTo(pt)
            else:
                temp_path.moveTo(pt)
                pen_down = True
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(AMBER), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(temp_path)
        p.setBrush(QColor(AMBER))
        p.setPen(Qt.NoPen)
        for i, period in enumerate(self.periods):
            if period.temperature_f is not None:
                p.drawEllipse(QPointF(x_at(i), y_temp(t_disp(period.temperature_f))), 2.3, 2.3)

        # X labels every six hours.
        p.setFont(QFont("DejaVu Sans", 6))
        p.setPen(QColor(MUTED))
        step = max(1, len(self.periods) // 8)
        for i in range(0, len(self.periods), step):
            local = to_local(self.periods[i].start, self.timezone_name)
            label = local.strftime("%a %I %p").lstrip("0").replace(" 0", " ") if local else ""
            p.drawText(QRectF(x_at(i) - 32, top + ph + 4, 64, 14), Qt.AlignHCenter | Qt.AlignTop, label)

        # Legend
        p.setPen(QColor(AMBER))
        p.drawText(QRectF(left, 0, 130, 12), Qt.AlignLeft | Qt.AlignVCenter, f"— Temperature ({temp_label})")
        p.setPen(QColor("#7da9d6"))
        p.drawText(QRectF(left + 136, 0, 150, 12), Qt.AlignLeft | Qt.AlignVCenter, "— Rain chance (%)")
        p.end()


class WindBarChartWidget(QWidget):
    """Paired wind / gust bars for the hourly forecast; missing values leave gaps."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.timezone_name = "UTC"
        self.wind_unit = "mph"
        self.periods: list = []
        self.missing_count = 0
        self.setMinimumHeight(128)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("48-hour wind and gust chart")
        self.setToolTip("Wind and gust bars. Hours without wind data are empty, not zero.")

    def set_periods(self, periods, timezone_name: str = "UTC", *, wind_unit: str = "mph") -> None:
        self.periods = sorted(periods or [], key=lambda p: to_utc(p.start))[:48]
        self.timezone_name = timezone_name or "UTC"
        self.wind_unit = wind_unit if wind_unit in {"mph", "kmh", "ms"} else "mph"
        self.missing_count = sum(1 for p in self.periods if p.wind_speed_mph is None and p.wind_gust_mph is None)
        self.setAccessibleDescription(
            f"{len(self.periods)} hourly periods; {self.missing_count} hours have no wind data."
        )
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        f = QFont("DejaVu Sans", 7)
        p.setFont(f)
        if not self.periods:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "No hourly wind data to chart")
            p.end()
            return
        left, right, top, bottom = 34.0, 10.0, 14.0, 22.0
        pw, ph = max(10.0, w - left - right), max(10.0, h - top - bottom)
        unit_label = {"mph": "mph", "kmh": "km/h", "ms": "m/s"}.get(self.wind_unit, "mph")
        factor = {"mph": 1.0, "kmh": 1.609344, "ms": 0.44704}.get(self.wind_unit, 1.0)
        values = []
        for period in self.periods:
            values.extend(float(v) * factor for v in (period.wind_speed_mph, period.wind_gust_mph) if v is not None)
        max_v = max([20.0] + values)
        max_v = math.ceil(max_v / 10.0) * 10.0

        p.setBrush(QColor("#08131f"))
        p.setPen(QPen(QColor(BORDER), 1.0))
        p.drawRoundedRect(QRectF(left, top, pw, ph), 6, 6)
        p.setFont(QFont("DejaVu Sans", 6))
        for k in (0, 0.5, 1.0):
            gy = top + ph * k
            p.setPen(QPen(QColor("#15273a"), 1.0))
            p.drawLine(QPointF(left, gy), QPointF(left + pw, gy))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(0, gy - 6, left - 5, 12), Qt.AlignRight | Qt.AlignVCenter, f"{max_v * (1 - k):.0f}")
        n = len(self.periods)
        slot = pw / n
        bar_w = max(1.5, slot * 0.32)
        for i, period in enumerate(self.periods):
            cx = left + slot * (i + 0.5)
            for offset, val, color in ((-bar_w * 0.55, period.wind_speed_mph, "#5f8eb9"),
                                       (bar_w * 0.55, period.wind_gust_mph, AMBER)):
                if val is None:
                    continue
                bh = ph * max(0.0, min(1.0, (float(val) * factor) / max_v))
                p.fillRect(QRectF(cx + offset - bar_w / 2, top + ph - bh, bar_w, bh), QColor(color))
        p.setFont(QFont("DejaVu Sans", 6))
        p.setPen(QColor(MUTED))
        step = max(1, n // 8)
        for i in range(0, n, step):
            local = to_local(self.periods[i].start, self.timezone_name)
            label = local.strftime("%a %I %p").lstrip("0").replace(" 0", " ") if local else ""
            cx = left + slot * (i + 0.5)
            p.drawText(QRectF(cx - 30, top + ph + 4, 60, 14), Qt.AlignHCenter | Qt.AlignTop, label)
        p.setPen(QColor("#5f8eb9"))
        p.drawText(QRectF(left, 0, 110, 12), Qt.AlignLeft | Qt.AlignVCenter, f"▮ Wind ({unit_label})")
        p.setPen(QColor(AMBER))
        p.drawText(QRectF(left + 60, 0, 110, 12), Qt.AlignLeft | Qt.AlignVCenter, "▮ Gust")
        p.end()


# ---------------------------------------------------------------------------
# Shared location selector helpers
# ---------------------------------------------------------------------------
def _is_sample_location(loc) -> bool:
    return bool(
        getattr(loc, "sample", False)
        or getattr(loc, "is_sample", False)
        or getattr(loc, "kind", "") == "sample"
    )


def location_entries(state) -> list:
    """Saved locations, built-in places and the active place, in one order."""
    entries: list = []
    seen: set[str] = set()
    for loc in list(getattr(state, "saved_locations", []) or []):
        lid = getattr(loc, "id", "")
        if lid and lid not in seen:
            entries.append(loc)
            seen.add(lid)
    for place in list(getattr(state, "places", []) or []):
        pid = getattr(place, "id", "")
        if pid and pid not in seen:
            entries.append(place)
            seen.add(pid)
    current = getattr(state, "place", None)
    if current is not None and getattr(current, "id", "") not in seen:
        entries.append(current)
    return entries


def location_display(loc) -> tuple[str, str]:
    """Return the combo label and tooltip for a place or saved location."""
    name = getattr(loc, "name", "") or getattr(loc, "label", "") or "Location"
    if _is_sample_location(loc):
        text = f"Sample: {name} (fixture data)"
        tip = "Fictional sample city. Fixture data only (replay/demo); not live weather and not an official alert check."
        return text, tip
    text = getattr(loc, "label", None) or name
    tip = f"{text} — live forecast, station observation, official alerts and nearest NEXRAD sites"
    return str(text), tip


def populate_location_combo(combo: QComboBox, state) -> None:
    """Fill a location switcher from state without emitting change signals."""
    if combo is None:
        return
    combo.blockSignals(True)
    try:
        combo.clear()
        current = getattr(state, "place", None)
        current_id = getattr(current, "id", "")
        wanted = -1
        for i, loc in enumerate(location_entries(state)):
            lid = getattr(loc, "id", "")
            text, tip = location_display(loc)
            combo.addItem(text, lid)
            combo.setItemData(i, tip, Qt.ToolTipRole)
            if lid == current_id:
                wanted = i
        if wanted < 0 and current is not None:
            text, tip = location_display(current)
            combo.addItem(text, current_id)
            combo.setItemData(combo.count() - 1, tip, Qt.ToolTipRole)
            wanted = combo.count() - 1
        if wanted >= 0:
            combo.setCurrentIndex(wanted)
    finally:
        combo.blockSignals(False)


def select_state_location(state, place_id: str) -> None:
    """Switch the shared active location from any workspace or header combo."""
    if not place_id or place_id == getattr(getattr(state, "place", None), "id", None):
        return
    place = next((loc for loc in location_entries(state)
                  if getattr(loc, "id", "") == place_id), None)
    if place is None:
        return
    to_place = getattr(place, "to_place", None)
    base_place = to_place() if callable(to_place) else place
    if _is_sample_location(place):
        set_mode = getattr(state, "set_app_mode", None)
        if callable(set_mode):
            try:
                set_mode(AppMode.REPLAY)
            except Exception:
                pass
        # set_app_mode(REPLAY) loads the sample itself; avoid a duplicate fetch.
        if getattr(getattr(state, "place", None), "id", None) != getattr(base_place, "id", None):
            load = getattr(state, "load_place", None)
            if callable(load):
                load(base_place)
        return
    saved_ids = {getattr(x, "id", "") for x in getattr(state, "saved_locations", []) or []}
    switch = getattr(state, "switch_location", None)
    if callable(switch) and place_id in saved_ids:
        try:
            switch(place_id)
            return
        except Exception:
            pass
    load = getattr(state, "load_place", None)
    if callable(load):
        load(base_place)
