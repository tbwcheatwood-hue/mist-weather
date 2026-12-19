"""Shared native widgets: brand mark, pills, shared timeline cursor."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ..contracts import AppMode, SpcLocationRisk
from ..util import get_zone, to_local, to_utc, utcnow

from .theme import (
    ACCENT,
    ACCENT_HOVER,
    ACCENT_WASH,
    ACTIVE_BORDER,
    AMBER,
    AMBER_DIM,
    BORDER,
    BORDER_HAIRLINE,
    CANVAS,
    DIM,
    GRAPHITE,
    INK_NAVY,
    LIVE_GREEN,
    LIVE_RED,
    MUTED,
    PANEL_ALT,
    PANEL_SHEEN_BOTTOM,
    PANEL_SHEEN_TOP,
    RED,
    SEVERE_AMBER,
    SEVERE_AMBER_BORDER,
    SPC_COLORS,
    SPC_RISK_RANK,
    TEXT,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    tone,
)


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


def _smooth_path(points: list[QPointF]) -> QPainterPath:
    """Catmull-Rom spline converted to cubic Bezier segments."""
    path = QPainterPath()
    if not points:
        return path
    path.moveTo(points[0])
    n = len(points)
    for i in range(n - 1):
        p0 = points[i - 1] if i > 0 else points[i]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[i + 2] if i + 2 < n else p2
        c1 = QPointF(p1.x() + (p2.x() - p0.x()) / 6.0, p1.y() + (p2.y() - p0.y()) / 6.0)
        c2 = QPointF(p2.x() - (p3.x() - p1.x()) / 6.0, p2.y() - (p3.y() - p1.y()) / 6.0)
        path.cubicTo(c1, c2, p2)
    return path


def _hex_rgba(hex_color: str, alpha: int) -> str:
    color = QColor(hex_color)
    if not color.isValid():
        color = QColor(ACCENT)
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {max(0, min(255, int(alpha))) / 255.0:.3f})"


def _fmt_clock(dt: datetime | None, tz: str = "UTC", fmt: str = "%I:%M %p") -> str:
    if dt is None:
        return "—"
    local = to_local(dt, tz)
    if local is None:
        return "—"
    text = local.strftime(fmt)
    return text.lstrip("0").replace(" 0", " ") if text else "—"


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
        p.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = self.width(), self.height()
        if w <= 4 or h <= 4:
            p.end()
            return
        cx, cy = w / 2.0, h / 2.0
        r = min(w, h) / 2.0 - 5.0
        # Recessed obsidian dial with subtle radial sheen.
        dial = QRadialGradient(QPointF(cx, cy - r * 0.25), r * 1.25)
        dial.setColorAt(0.0, QColor("#1a2839"))
        dial.setColorAt(0.65, QColor("#101b29"))
        dial.setColorAt(1.0, QColor(CANVAS))
        p.setPen(QPen(QColor(BORDER_HAIRLINE), 1.4))
        p.setBrush(QBrush(dial))
        p.drawEllipse(QPointF(cx, cy), r, r)
        # Inner ring.
        p.setPen(QPen(QColor(45, 68, 92, 150), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), r * 0.68, r * 0.68)
        # 16 cardinal ticks; the four principal ticks are longer and brighter.
        for i in range(16):
            ang = math.radians(i * 22.5 - 90)
            major = i % 4 == 0
            outer = r * 0.96
            inner = r * (0.80 if major else 0.87)
            p.setPen(QPen(QColor(TEXT_SECONDARY if major else "#3a526b"), 1.3 if major else 1.0))
            p.drawLine(QPointF(cx + math.cos(ang) * inner, cy + math.sin(ang) * inner),
                       QPointF(cx + math.cos(ang) * outer, cy + math.sin(ang) * outer))
        f = QFont("DejaVu Sans", 6)
        f.setBold(True)
        p.setFont(f)
        for label, ang in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
            rad = math.radians(ang - 90)
            tx = cx + math.cos(rad) * (r - 8)
            ty = cy + math.sin(rad) * (r - 8)
            p.setPen(QColor(ACCENT if label == "N" else TEXT_SECONDARY))
            p.drawText(QRectF(tx - 7, ty - 6, 14, 12), Qt.AlignCenter, label)
        # Gust arc: a glowing outer arc proportional to gust / sustained speed.
        if self.direction_deg is not None and self.speed_mph and self.gust_mph:
            try:
                ratio = max(0.0, min(1.0, float(self.speed_mph) / max(1.0, float(self.gust_mph))))
            except (TypeError, ValueError):
                ratio = 1.0
            arc_r = r * 0.46
            span = -160.0 * (1.0 - 0.55 * ratio)
            p.setPen(QPen(QColor(SEVERE_AMBER), 2.0, Qt.SolidLine, Qt.RoundCap))
            rect = QRectF(cx - arc_r, cy - arc_r, arc_r * 2, arc_r * 2)
            p.drawArc(rect, int((90 + 80) * 16), int(span * 16))
        if self.direction_deg is None:
            p.setPen(QColor(TEXT_MUTED))
            p.setFont(QFont("DejaVu Sans", 10))
            p.drawText(self.rect(), Qt.AlignCenter, "—")
            p.end()
            return
        # Meteorological convention: direction is where wind comes FROM.
        rad = math.radians(self.direction_deg)
        tail = QPointF(cx + math.sin(rad) * r * 0.56, cy - math.cos(rad) * r * 0.56)
        tip = QPointF(cx - math.sin(rad) * r * 0.56, cy + math.cos(rad) * r * 0.56)
        # Soft glow underlay, then crisp teal shaft.
        p.setPen(QPen(QColor(45, 212, 191, 46), 6.0, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(tail, tip)
        p.setPen(QPen(QColor(ACCENT), 2.4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(tail, tip)
        side = math.radians(self.direction_deg + 90)
        back = math.radians(self.direction_deg)
        ah = r * 0.22
        head = tail  # arrowhead marks where the wind comes from
        b1 = QPointF(head.x() - math.sin(back) * ah + math.sin(side) * ah * 0.55,
                     head.y() + math.cos(back) * ah - math.cos(side) * ah * 0.55)
        b2 = QPointF(head.x() - math.sin(back) * ah - math.sin(side) * ah * 0.55,
                     head.y() + math.cos(back) * ah + math.cos(side) * ah * 0.55)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(ACCENT_HOVER))
        p.drawPolygon(QPolygonF([head, b1, b2]))
        p.setBrush(QColor(CANVAS))
        p.setPen(QPen(QColor(ACCENT), 1.4))
        p.drawEllipse(QPointF(cx, cy), 2.8, 2.8)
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
        if w <= 4 or h <= 2:
            p.end()
            return
        y = h / 2.0
        track = QRectF(2, y - 2.0, max(1, w - 4), 4.0)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1b2a3c"))
        p.drawRoundedRect(track, 2.0, 2.0)
        if self.fraction is not None:
            fill_w = max(2.0, (w - 4) * self.fraction)
            grad = QLinearGradient(2, y, 2 + max(fill_w, 1), y)
            if self.is_daytime:
                grad.setColorAt(0.0, QColor("#f59e0b"))
                grad.setColorAt(0.55, QColor("#fbbf24"))
                grad.setColorAt(1.0, QColor(ACCENT))
            else:
                grad.setColorAt(0.0, QColor("#334155"))
                grad.setColorAt(1.0, QColor(TEXT_MUTED))
            p.setBrush(QBrush(grad))
            p.drawRoundedRect(QRectF(2, y - 2.0, fill_w, 4.0), 2.0, 2.0)
            # Halo + bright marker for the current sun position.
            if self.is_daytime:
                p.setBrush(QColor(45, 212, 191, 48))
                p.drawEllipse(QPointF(2 + fill_w, y), 7.5, 7.5)
                p.setBrush(QColor("#fef3c7"))
                p.setPen(QPen(QColor("#fbbf24"), 1.4))
            else:
                p.setBrush(QColor(INK_NAVY))
                p.setPen(QPen(QColor(TEXT_MUTED), 1.4))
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
        self.hover_index = -1
        self.setMouseTracking(True)
        self.setAccessibleName("48-hour temperature and precipitation probability chart")
        self.setToolTip("Forecast chart. Missing temperature or rain chance is drawn as a gap, never zero.")

    def mouseMoveEvent(self, event):
        if self.periods:
            left, right = 36.0, 34.0
            pw = max(10.0, self.width() - left - right)
            x = event.position().x()
            if self.width() > left + right + 2:
                idx = round((x - left) / pw * (len(self.periods) - 1))
                idx = max(0, min(len(self.periods) - 1, int(idx)))
                if idx != self.hover_index:
                    self.hover_index = idx
                    self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.hover_index = -1
        self.update()
        super().leaveEvent(event)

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

        # Temperature curve as smooth Bezier spline with translucent teal area fill,
        # broken into contiguous runs at missing values.
        runs: list[list[tuple[int, QPointF]]] = []
        current_run: list[tuple[int, QPointF]] = []
        for i, period in enumerate(self.periods):
            if period.temperature_f is None:
                if current_run:
                    runs.append(current_run)
                    current_run = []
                continue
            current_run.append((i, QPointF(x_at(i), y_temp(t_disp(period.temperature_f)))))
        if current_run:
            runs.append(current_run)
        grad = QLinearGradient(0, top, 0, top + ph)
        grad.setColorAt(0.0, QColor(45, 212, 191, 118))
        grad.setColorAt(0.55, QColor(45, 212, 191, 44))
        grad.setColorAt(1.0, QColor(45, 212, 191, 0))
        for run in runs:
            pts = [pt for _, pt in run]
            spline = _smooth_path(pts)
            if len(pts) >= 2:
                area = QPainterPath(spline)
                area.lineTo(pts[-1].x(), top + ph - 1)
                area.lineTo(pts[0].x(), top + ph - 1)
                area.closeSubpath()
                p.setPen(Qt.NoPen)
                p.setBrush(QBrush(grad))
                p.drawPath(area)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(ACCENT), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(spline)
            p.setBrush(QColor(ACCENT_HOVER))
            p.setPen(Qt.NoPen)
            if len(pts) <= 12:
                for pt in pts:
                    p.drawEllipse(pt, 2.1, 2.1)

        # Hover crosshair with a compact tooltip.
        if 0 <= self.hover_index < len(self.periods):
            hi = self.hover_index
            hp = self.periods[hi]
            hx = x_at(hi)
            p.setPen(QPen(QColor(ACCENT), 1.1, Qt.DashLine))
            p.drawLine(QPointF(hx, top), QPointF(hx, top + ph))
            if hp.temperature_f is not None:
                hp_pt = QPointF(hx, y_temp(t_disp(hp.temperature_f)))
                p.setPen(QPen(QColor(ACCENT_HOVER), 1.5))
                p.setBrush(QColor(CANVAS))
                p.drawEllipse(hp_pt, 3.4, 3.4)
            local = to_local(hp.start, self.timezone_name)
            t_line = f"{local.strftime('%a %I %p').lstrip('0').replace(' 0', ' ')}" if local else "—"
            temp_line = ("—" if hp.temperature_f is None
                         else f"{t_disp(hp.temperature_f):.0f}{temp_label}")
            pop_line = ("rain —" if hp.pop_percent is None else f"rain {float(hp.pop_percent):g}%")
            box_w, box_h = 112.0, 42.0
            bx = min(max(left + 2.0, hx + 8.0), left + pw - box_w - 2.0)
            by = top + 4.0
            p.setPen(QPen(QColor(ACTIVE_BORDER), 1.0))
            p.setBrush(QColor(9, 13, 20, 232))
            p.drawRoundedRect(QRectF(bx, by, box_w, box_h), 5, 5)
            p.setFont(QFont("DejaVu Sans", 6))
            p.setPen(QColor(TEXT_PRIMARY))
            p.drawText(QRectF(bx + 6, by + 3, box_w - 10, 12), Qt.AlignLeft | Qt.AlignVCenter, t_line)
            p.setPen(QColor(ACCENT))
            p.drawText(QRectF(bx + 6, by + 15, box_w - 10, 12), Qt.AlignLeft | Qt.AlignVCenter, temp_line)
            p.setPen(QColor("#7db8ee"))
            p.drawText(QRectF(bx + 6, by + 27, box_w - 10, 12), Qt.AlignLeft | Qt.AlignVCenter, pop_line)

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
# Severe-tactical & telemetry widgets (obsidian / teal upgrade)
# ---------------------------------------------------------------------------
def alert_polygon_rings(geometry) -> list[list[tuple[float, float]]]:
    """Extract (lon, lat) rings from a GeoJSON Polygon / MultiPolygon geometry."""
    if not isinstance(geometry, dict):
        return []
    gtype = str(geometry.get("type", "")).lower()
    coords = geometry.get("coordinates")

    def _ring(raw) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        if not isinstance(raw, (list, tuple)):
            return out
        for pt in raw:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                try:
                    out.append((float(pt[0]), float(pt[1])))
                except (TypeError, ValueError):
                    continue
        return out if len(out) >= 3 else []

    rings: list[list[tuple[float, float]]] = []
    if gtype == "polygon" and isinstance(coords, (list, tuple)):
        for raw in coords:
            ring = _ring(raw)
            if ring:
                rings.append(ring)
    elif gtype == "multipolygon" and isinstance(coords, (list, tuple)):
        for poly in coords:
            if isinstance(poly, (list, tuple)):
                for raw in poly:
                    ring = _ring(raw)
                    if ring:
                        rings.append(ring)
    elif gtype == "geometrycollection" and isinstance(geometry.get("geometries"), (list, tuple)):
        for sub in geometry["geometries"]:
            rings.extend(alert_polygon_rings(sub))
    return rings


class AlertMiniMap(QWidget):
    """Dark vector mini-map of an official NWS alert polygon + active location."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rings: list[list[tuple[float, float]]] = []
        self.location: tuple[float, float] | None = None
        self.accent = SEVERE_AMBER
        self.has_geometry = False
        self.setMinimumHeight(84)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("Alert polygon mini-map")
        self.setToolTip("Official NWS alert polygon outline; active location marked with a dot.")

    def set_geometry(self, geometry=None, location=None, accent: str | None = None) -> None:
        self.rings = alert_polygon_rings(geometry)
        self.has_geometry = bool(self.rings)
        if location is not None and len(location) >= 2:
            try:
                self.location = (float(location[0]), float(location[1]))
            except (TypeError, ValueError):
                pass
        if accent:
            self.accent = accent
        if not self.has_geometry:
            self.setToolTip("Alert polygon geometry not supplied — stylized outline shown.")
        self.update()

    def _project_points(self, plot: QRectF):
        lons: list[float] = []
        lats: list[float] = []
        for ring in self.rings:
            lons.extend(lon for lon, _ in ring)
            lats.extend(lat for _, lat in ring)
        if self.location is not None:
            lons.append(self.location[0])
            lats.append(self.location[1])
        if not lons:
            return None
        mid_lat = (min(lats) + max(lats)) / 2.0
        cos_lat = max(0.2, math.cos(math.radians(mid_lat)))
        xs = [lon * cos_lat for lon in lons]
        x_lo, x_hi = min(xs), max(xs)
        y_lo, y_hi = min(lats), max(lats)
        x_span = max(1e-4, x_hi - x_lo)
        y_span = max(1e-4, y_hi - y_lo)
        pad = 12.0
        avail_w = max(4.0, plot.width() - 2 * pad)
        avail_h = max(4.0, plot.height() - 2 * pad)
        scale = min(avail_w / x_span, avail_h / y_span)
        ox = plot.x() + plot.width() / 2.0 - ((x_lo + x_hi) / 2.0) * scale
        oy = plot.y() + plot.height() / 2.0 + ((y_lo + y_hi) / 2.0) * scale

        def project(lon: float, lat: float) -> QPointF:
            return QPointF(ox + lon * cos_lat * scale, oy - lat * scale)

        return project

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        if w <= 4 or h <= 4:
            p.end()
            return
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor("#0d1622"))
        bg.setColorAt(1.0, QColor("#080d15"))
        p.setPen(QPen(QColor(SEVERE_AMBER_BORDER), 1.0))
        p.setBrush(QBrush(bg))
        p.drawRoundedRect(rect, 6, 6)
        # Subtle graticule.
        p.setPen(QPen(QColor(148, 178, 212, 22), 1.0))
        for i in range(1, 4):
            gx = rect.x() + rect.width() * i / 4.0
            gy = rect.y() + rect.height() * i / 4.0
            p.drawLine(QPointF(gx, rect.y() + 2), QPointF(gx, rect.y() + rect.height() - 2))
            p.drawLine(QPointF(rect.x() + 2, gy), QPointF(rect.x() + rect.width() - 2, gy))
        inner = rect.adjusted(4, 4, -4, -4)
        accent = QColor(self.accent)
        project = self._project_points(inner)
        if self.has_geometry and project is not None:
            for ring in self.rings:
                poly = QPolygonF([project(lon, lat) for lon, lat in ring])
                fill = QColor(accent)
                fill.setAlpha(58)
                p.setBrush(QBrush(fill))
                p.setPen(QPen(accent, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolygon(poly)
        else:
            # Stylized fallback polygon around the location (or centre).
            cx, cy = inner.center().x(), inner.center().y()
            rx, ry = inner.width() * 0.24, inner.height() * 0.28
            raw = [(-0.6, -0.85), (0.45, -0.55), (0.95, 0.15), (0.35, 0.9), (-0.65, 0.55), (-0.95, -0.15)]
            poly = QPolygonF([QPointF(cx + dx * rx, cy + dy * ry) for dx, dy in raw])
            fill = QColor(accent)
            fill.setAlpha(36)
            p.setBrush(QBrush(fill))
            p.setPen(QPen(accent, 1.4, Qt.DashLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolygon(poly)
        loc = self.location
        if loc is not None and project is not None:
            pt = project(loc[0], loc[1])
            pt = QPointF(min(max(pt.x(), inner.x() + 4), inner.right() - 4),
                         min(max(pt.y(), inner.y() + 4), inner.bottom() - 4))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(45, 212, 191, 54))
            p.drawEllipse(pt, 7.5, 7.5)
            p.setBrush(QColor(TEXT_PRIMARY))
            p.setPen(QPen(QColor(ACCENT), 1.6))
            p.drawEllipse(pt, 3.4, 3.4)
        p.end()


class SevereAlertMiniMapCard(QFrame):
    """Amber-framed severe weather card with vector mini-map and live countdown."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("severeCard")
        self._alert = None
        self._tz = "UTC"
        self._location: tuple[float, float] | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(5)
        header = QHBoxLayout()
        header.setSpacing(6)
        icon = QLabel("⚠")
        icon.setStyleSheet(f"color: {SEVERE_AMBER}; font-size: 14px; font-weight: 700;")
        header.addWidget(icon)
        self.title_label = QLabel("NO ACTIVE SEVERE ALERTS")
        self.title_label.setObjectName("severeAlertTitle")
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet(
            f"color: {SEVERE_AMBER}; font-size: 11px; font-weight: 800; letter-spacing: 0.6px;"
        )
        header.addWidget(self.title_label, 1)
        self.event_pill = Pill("ACTIVE", "amber")
        self.event_pill.setObjectName("severeEventPill")
        self.event_pill.setVisible(False)
        header.addWidget(self.event_pill)
        lay.addLayout(header)
        self.meta_label = QLabel("NWS alert polygons will appear here when issued.")
        self.meta_label.setObjectName("severeAlertMeta")
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")
        lay.addWidget(self.meta_label)
        self.map = AlertMiniMap()
        self.map.setObjectName("alertMiniMap")
        lay.addWidget(self.map)
        self.countdown = QLabel("")
        self.countdown.setObjectName("severeAlertCountdown")
        self.countdown.setStyleSheet(f"color: {SEVERE_AMBER}; font-size: 11px; font-weight: 700;")
        lay.addWidget(self.countdown)

    @property
    def alert(self):
        return self._alert

    @property
    def rings(self):
        return self.map.rings

    def set_location(self, lat, lon) -> None:
        try:
            self._location = (float(lat), float(lon))
        except (TypeError, ValueError):
            self._location = None
        self.map.set_geometry(self._alert.geometry if self._alert is not None else None,
                              self._location, accent=SEVERE_AMBER)

    def set_alert(self, alert=None, *, now: datetime | None = None, tz: str = "UTC", location=None) -> None:
        self._alert = alert
        self._tz = tz or "UTC"
        if location is not None:
            try:
                self._location = (float(location[0]), float(location[1]))
            except (TypeError, ValueError, IndexError):
                pass
        now_utc = to_utc(now or utcnow())
        if alert is None:
            self.title_label.setText("NO ACTIVE SEVERE ALERTS")
            self.meta_label.setText("NWS alert polygons appear here when issued for this location.")
            self.countdown.setText("")
            self.event_pill.setVisible(False)
            self.map.set_geometry(None, self._location, accent=SEVERE_AMBER)
            self.setToolTip("No active official alert polygon for the selected location.")
            return
        event = (alert.event or "SEVERE WEATHER ALERT").upper()
        self.title_label.setText(event)
        self.event_pill.setText("ACTIVE")
        self.event_pill.setVisible(True)
        short_id = (alert.source_id or alert.id or "alert").split(":")[-1]
        if len(short_id) > 14:
            short_id = short_id[-14:]
        expiry = alert.expires or alert.ends
        exp_text = _fmt_clock(expiry, self._tz) if expiry is not None else "—"
        if expiry is not None:
            try:
                tz_abbr = to_local(expiry, self._tz).strftime("%Z") if to_local(expiry, self._tz) else ""
            except Exception:
                tz_abbr = ""
            exp_text = f"{exp_text} {tz_abbr}".strip()
        self.meta_label.setText(f"#{short_id}  ·  EXP {exp_text}")
        self.map.set_geometry(alert.geometry, self._location, accent=SEVERE_AMBER)
        if expiry is None:
            self.countdown.setText("Expiry time not supplied")
        else:
            remaining = (to_utc(expiry) - now_utc).total_seconds()
            if remaining <= 0:
                self.countdown.setText("EXPIRED")
            else:
                hours, rem = divmod(int(remaining), 3600)
                minutes = rem // 60
                if hours >= 48:
                    days = hours // 24
                    self.countdown.setText(f"{days}d {hours % 24}h remaining")
                elif hours:
                    self.countdown.setText(f"{hours}h {minutes:02d}m remaining")
                else:
                    self.countdown.setText(f"{max(1, minutes)}m remaining")
        self.setToolTip(f"{alert.event} · {alert.area_desc or 'Area not stated'} · expires {exp_text}")


class SpcRiskPill(QLabel):
    """Compact official-color SPC outlook risk pill (e.g. SPC DAY 1 · SLGT)."""

    def __init__(self, parent=None):
        super().__init__("", parent)
        self.setObjectName("spcRiskPill")
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.label: str | None = None
        self.day = 1
        self.rank = 0
        self.color = ACCENT
        self.setVisible(False)

    def set_risk(self, risk=None, *, day: int | None = None, label: str | None = None,
                 rank: int | None = None, product: str = "cat") -> None:
        if day is not None:
            self.day = int(day)
        if isinstance(risk, SpcLocationRisk):
            label = risk.day1_label if label is None else label
            if rank is None:
                rank = risk.day1_rank
        elif isinstance(risk, str) and label is None:
            label = risk
        clean = (label or "").strip().upper()
        if not clean:
            self.label = None
            self.rank = 0
            self.setText("")
            self.setVisible(False)
            self.setToolTip("")
            return
        self.label = clean
        if rank is None:
            try:
                rank = int(SPC_RISK_RANK.get(clean, 0))
            except (TypeError, ValueError):
                rank = 0
        if not rank and product == "cat":
            rank = SPC_RISK_RANK.get(clean, 0)
        self.rank = int(rank or 0)
        if clean in SPC_COLORS:
            self.color = SPC_COLORS[clean]
        elif self.rank:
            by_rank = {v: k for k, v in SPC_RISK_RANK.items()}
            self.color = SPC_COLORS.get(by_rank.get(min(self.rank, 6), ""), SEVERE_AMBER)
        else:
            self.color = SEVERE_AMBER
        display = clean if clean.endswith("%") else clean
        self.setText(f"SPC DAY {self.day} · {display}")
        self.setStyleSheet(
            f"background: {_hex_rgba(self.color, 40)}; color: {self.color}; "
            f"border: 1px solid {_hex_rgba(self.color, 150)}; border-radius: 9px; "
            "padding: 3px 9px; font-size: 10px; font-weight: 800; letter-spacing: 0.8px;"
        )
        self.setToolTip(f"NOAA Storm Prediction Center Day {self.day} outlook: {clean}")
        self.setVisible(True)


class StormCellPill(QLabel):
    """High-visibility approaching storm-cell ETA pill (e.g. CELL KFTG-04 · 64 dBZ · ETA 22m)."""

    def __init__(self, parent=None):
        super().__init__("", parent)
        self.setObjectName("stormCellPill")
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.cell = None
        self.setVisible(False)

    def set_cell(self, cell=None, *, prefix: str = "CELL") -> None:
        if cell is None:
            self.cell = None
            self.setText("")
            self.setVisible(False)
            self.setToolTip("")
            return
        self.cell = cell
        bits = [f"{prefix} {getattr(cell, 'cell_id', '') or '—'}", f"{float(getattr(cell, 'peak_dbz', 0.0) or 0.0):.0f} dBZ"]
        eta = getattr(cell, "eta_minutes", None)
        if eta is not None:
            bits.append(f"ETA {float(eta):.0f}m")
        elif getattr(cell, "closest_approach_nm", None) is not None:
            bits.append(f"{float(cell.closest_approach_nm):.0f} NM")
        self.setText(" · ".join(bits))
        if eta is not None and float(eta) <= 15:
            color = LIVE_RED
        elif eta is not None and float(eta) <= 45:
            color = SEVERE_AMBER
        else:
            color = ACCENT
        self.setStyleSheet(
            f"background: {_hex_rgba(color, 38)}; color: {color}; "
            f"border: 1px solid {_hex_rgba(color, 150)}; border-radius: 9px; "
            "padding: 3px 9px; font-size: 10px; font-weight: 800; letter-spacing: 0.5px;"
        )
        speed = float(getattr(cell, "speed_mph", 0.0) or 0.0)
        heading = float(getattr(cell, "heading_deg", 0.0) or 0.0)
        self.setToolTip(
            f"Tracked cell {getattr(cell, 'cell_id', '')} · peak {float(getattr(cell, 'peak_dbz', 0.0) or 0.0):.0f} dBZ · "
            f"echo top {float(getattr(cell, 'echo_top_km', 0.0) or 0.0):.1f} km · moving {speed:.0f} mph at {heading:.0f}°"
        )
        self.setVisible(True)


class DryWindowHeatbar(QWidget):
    """Segmented hourly suitability heatbar with percentage score and window range."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(54)
        self.setMaximumHeight(64)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("Dry-window suitability heatbar")
        self.segments: list[dict] = []
        self.score_percent: float | None = None
        self.headline_text = ""
        self.window_text = ""
        self.good_count = 0

    @staticmethod
    def _status_for(period, preset) -> str:
        pop = getattr(period, "pop_percent", None)
        if preset is None:
            return "unknown" if pop is None else "good"
        if pop is None:
            return "unknown"
        max_pop = float(getattr(preset, "max_precip_prob", 30.0))
        if float(pop) <= max_pop:
            pop_status = "good"
        elif float(pop) <= max_pop + 15.0:
            pop_status = "marginal"
        else:
            return "poor"
        wind = getattr(period, "wind_gust_mph", None)
        if wind is None:
            wind = getattr(period, "wind_speed_mph", None)
        max_wind = getattr(preset, "max_wind_mph", None)
        wind_bad = max_wind is not None and wind is not None and float(wind) > float(max_wind)
        temp = getattr(period, "temperature_f", None)
        temp_bad = False
        if temp is not None:
            min_t = getattr(preset, "min_temp_f", None)
            max_t = getattr(preset, "max_temp_f", None)
            temp_bad = (min_t is not None and float(temp) < float(min_t)) or (
                max_t is not None and float(temp) > float(max_t))
        if pop_status == "marginal" or wind_bad or temp_bad:
            return "marginal"
        return "good"

    def set_periods(self, periods, timezone_name: str = "UTC", *, preset=None,
                    now: datetime | None = None, result=None, limit: int = 12) -> None:
        now_utc = to_utc(now or utcnow())
        ordered = sorted(periods or [], key=lambda p: to_utc(p.start))
        upcoming = [p for p in ordered if getattr(p, "end", None) is None or to_utc(p.end) > now_utc]
        window = (upcoming or ordered)[:max(1, int(limit))]
        colors = {"good": LIVE_GREEN, "marginal": SEVERE_AMBER, "poor": LIVE_RED, "unknown": TEXT_MUTED}
        self.segments = []
        for period in window:
            status = self._status_for(period, preset)
            local = to_local(period.start, timezone_name)
            label = local.strftime("%I%p").lstrip("0") if local else "—"
            self.segments.append({
                "status": status,
                "color": colors[status],
                "label": label.replace("AM", "a").replace("PM", "p"),
                "period": period,
            })
        total = len(self.segments)
        self.good_count = sum(1 for s in self.segments if s["status"] == "good")
        if total == 0:
            self.score_percent = None
            self.headline_text = "NO FORECAST DATA"
            self.window_text = ""
        else:
            self.score_percent = round(100.0 * self.good_count / total)
            self.headline_text = (f"{self.score_percent:.0f}% FAVORABLE WINDOW"
                                  if self.good_count else "NO FAVORABLE WINDOW")
            best_run: tuple[int, int] | None = None
            i = 0
            while i < total:
                if self.segments[i]["status"] == "good":
                    j = i
                    while j + 1 < total and self.segments[j + 1]["status"] == "good":
                        j += 1
                    if best_run is None or (j - i) > (best_run[1] - best_run[0]):
                        best_run = (i, j)
                    i = j + 1
                else:
                    i += 1
            if best_run is not None:
                start_p = self.segments[best_run[0]]["period"]
                end_p = self.segments[best_run[1]]["period"]
                start_lbl = _fmt_clock(start_p.start, timezone_name, "%I:%M %p")
                end_lbl = _fmt_clock(end_p.end, timezone_name, "%I:%M %p")
                if end_lbl.endswith(":00 "):
                    end_lbl = end_lbl.replace(":00 ", " ")
                if start_lbl.endswith(":00 "):
                    start_lbl = start_lbl.replace(":00 ", " ")
                self.window_text = f"{start_lbl} – {end_lbl}"
            else:
                self.window_text = ""
        self.setToolTip(
            (self.headline_text + (f" · {self.window_text}" if self.window_text else ""))
            + " · Emerald = within limits, amber = marginal, crimson = exceeds limits."
        )
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = self.width(), self.height()
        if w <= 8 or h <= 8:
            p.end()
            return
        n = len(self.segments)
        if not n:
            p.setPen(QColor(TEXT_MUTED))
            p.setFont(QFont("DejaVu Sans", 7))
            p.drawText(self.rect(), Qt.AlignCenter, "No hourly periods to score")
            p.end()
            return
        pad_x = 2.0
        gap = 2.0
        top = 2.0
        bar_h = 18.0
        seg_w = max(2.0, (w - 2 * pad_x - gap * (n - 1)) / n)
        for i, seg in enumerate(self.segments):
            x = pad_x + i * (seg_w + gap)
            color = QColor(seg["color"])
            if seg["status"] == "unknown":
                color.setAlpha(90)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(color))
            p.drawRoundedRect(QRectF(x, top, seg_w, bar_h), 2.5, 2.5)
            if seg["status"] == "good":
                p.setBrush(QColor(255, 255, 255, 44))
                p.drawRoundedRect(QRectF(x + 1, top + 1, max(1.0, seg_w - 2), 4.0), 1.5, 1.5)
        # Hour ticks.
        p.setFont(QFont("DejaVu Sans", 6))
        step = 1 if n <= 8 else 2
        for i, seg in enumerate(self.segments):
            if i % step != 0 and i != n - 1:
                continue
            x = pad_x + i * (seg_w + gap)
            p.setPen(QColor(TEXT_MUTED))
            p.drawText(QRectF(x - 10, top + bar_h + 3, max(seg_w + 20, 26), 14),
                       Qt.AlignLeft | Qt.AlignVCenter, seg["label"])
        p.end()


class SplineForecastChart(QWidget):
    """Compact 48-hour smooth spline area chart: temperature + rain-chance wave."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.timezone_name = "UTC"
        self.temperature_unit = "F"
        self.periods: list = []
        self.missing_temp_count = 0
        self.missing_pop_count = 0
        self.hover_index = -1
        self.setMinimumHeight(128)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setAccessibleName("Compact 48-hour temperature and precipitation spline chart")
        self.setToolTip("Compact 48-hour trend. Missing values are drawn as gaps, never zero.")

    def set_periods(self, periods, timezone_name: str = "UTC", *, temperature_unit: str = "F") -> None:
        ordered = sorted(periods or [], key=lambda p: to_utc(p.start))
        self.periods = ordered[:48]
        self.timezone_name = timezone_name or "UTC"
        self.temperature_unit = "C" if str(temperature_unit).upper() == "C" else "F"
        self.missing_temp_count = sum(1 for p in self.periods if p.temperature_f is None)
        self.missing_pop_count = sum(1 for p in self.periods if p.pop_percent is None)
        self.hover_index = -1
        self.update()

    def period_count(self) -> int:
        return len(self.periods)

    def _plot_rect(self) -> tuple[float, float, float, float]:
        left, right, top, bottom = 8.0, 8.0, 10.0, 18.0
        return left, max(10.0, self.width() - left - right), top, max(10.0, self.height() - top - bottom)

    def index_at(self, x: float) -> int:
        if not self.periods:
            return -1
        left, pw, _top, _ph = self._plot_rect()
        if len(self.periods) == 1:
            return 0
        idx = round((x - left) / pw * (len(self.periods) - 1))
        return max(0, min(len(self.periods) - 1, int(idx)))

    def mouseMoveEvent(self, event):
        idx = self.index_at(event.position().x())
        if idx != self.hover_index:
            self.hover_index = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.hover_index = -1
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = self.width(), self.height()
        if w <= 10 or h <= 10:
            p.end()
            return
        if not self.periods:
            p.setPen(QColor(TEXT_MUTED))
            p.setFont(QFont("DejaVu Sans", 7))
            p.drawText(self.rect(), Qt.AlignCenter, "No hourly forecast data to chart")
            p.end()
            return
        left, pw, top, ph = self._plot_rect()

        def t_disp(value_f: float) -> float:
            return (float(value_f) - 32.0) * 5.0 / 9.0 if self.temperature_unit == "C" else float(value_f)

        temp_label = "°C" if self.temperature_unit == "C" else "°F"
        temps = [t_disp(p.temperature_f) for p in self.periods if p.temperature_f is not None]
        if temps:
            t_lo, t_hi = min(temps), max(temps)
            if t_hi - t_lo < 8:
                mid = (t_hi + t_lo) / 2.0
                t_lo, t_hi = mid - 4.0, mid + 4.0
            t_lo -= 2.0
            t_hi += 2.0
        else:
            t_lo, t_hi = 0.0, 100.0

        n = len(self.periods)

        def x_at(i: int) -> float:
            return left + pw / 2.0 if n == 1 else left + i * pw / (n - 1)

        def y_temp(t: float) -> float:
            return top + ph * (1.0 - (t - t_lo) / (t_hi - t_lo))

        def y_pop(pop: float) -> float:
            return top + ph * (1.0 - max(0.0, min(100.0, pop)) / 100.0)

        # Subtle baseline grid.
        p.setPen(QPen(QColor(148, 178, 212, 24), 1.0))
        for k in range(1, 4):
            gy = top + ph * k / 4.0
            p.drawLine(QPointF(left, gy), QPointF(left + pw, gy))

        # Rain-chance wave (smooth, broken at gaps).
        pop_runs: list[list[QPointF]] = []
        run: list[QPointF] = []
        for i, period in enumerate(self.periods):
            if period.pop_percent is None:
                if run:
                    pop_runs.append(run)
                    run = []
                continue
            run.append(QPointF(x_at(i), y_pop(float(period.pop_percent))))
        if run:
            pop_runs.append(run)
        for pts in pop_runs:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(56, 189, 248, 220), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(_smooth_path(pts))

        # Temperature spline with translucent teal gradient fill.
        temp_runs: list[list[tuple[int, QPointF]]] = []
        cur: list[tuple[int, QPointF]] = []
        for i, period in enumerate(self.periods):
            if period.temperature_f is None:
                if cur:
                    temp_runs.append(cur)
                    cur = []
                continue
            cur.append((i, QPointF(x_at(i), y_temp(t_disp(period.temperature_f)))))
        if cur:
            temp_runs.append(cur)
        grad = QLinearGradient(0, top, 0, top + ph)
        grad.setColorAt(0.0, QColor(45, 212, 191, 140))
        grad.setColorAt(0.5, QColor(45, 212, 191, 52))
        grad.setColorAt(1.0, QColor(45, 212, 191, 0))
        for temp_run in temp_runs:
            pts = [pt for _, pt in temp_run]
            spline = _smooth_path(pts)
            if len(pts) >= 2:
                area = QPainterPath(spline)
                area.lineTo(pts[-1].x(), top + ph)
                area.lineTo(pts[0].x(), top + ph)
                area.closeSubpath()
                p.setPen(Qt.NoPen)
                p.setBrush(QBrush(grad))
                p.drawPath(area)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(ACCENT), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(spline)
            if len(pts) == 1:
                p.setBrush(QColor(ACCENT))
                p.setPen(Qt.NoPen)
                p.drawEllipse(pts[0], 2.4, 2.4)

        # X axis ticks: a handful of local hours across the window.
        p.setFont(QFont("DejaVu Sans", 6))
        p.setPen(QColor(TEXT_MUTED))
        tick_step = max(1, n // 6)
        for i in range(0, n, tick_step):
            local = to_local(self.periods[i].start, self.timezone_name)
            if local is None:
                continue
            lbl = local.strftime("%I%p").lstrip("0").replace("AM", "a").replace("PM", "p")
            x = x_at(i)
            align = Qt.AlignHCenter
            rect = QRectF(x - 18, top + ph + 2, 36, 14)
            if i == 0:
                rect = QRectF(left, top + ph + 2, 40, 14)
                align = Qt.AlignLeft
            elif i >= n - tick_step or i + tick_step >= n:
                rect = QRectF(left + pw - 40, top + ph + 2, 40, 14)
                align = Qt.AlignRight
            p.drawText(rect, align | Qt.AlignVCenter, lbl)

        # Temperature scale hints (top-left / bottom-left inside plot).
        p.setFont(QFont("DejaVu Sans", 6))
        p.setPen(QColor(TEXT_SECONDARY))
        p.drawText(QRectF(left + 2, top + 1, 80, 12), Qt.AlignLeft | Qt.AlignVCenter,
                   f"{t_hi:.0f}{temp_label}")
        p.drawText(QRectF(left + 2, top + ph - 13, 80, 12), Qt.AlignLeft | Qt.AlignVCenter,
                   f"{t_lo:.0f}{temp_label}")

        # Hover crosshair tooltip.
        if 0 <= self.hover_index < n:
            hi = self.hover_index
            hp = self.periods[hi]
            hx = x_at(hi)
            p.setPen(QPen(QColor(ACCENT), 1.0, Qt.DashLine))
            p.drawLine(QPointF(hx, top), QPointF(hx, top + ph))
            if hp.temperature_f is not None:
                p.setPen(QPen(QColor(ACCENT_HOVER), 1.5))
                p.setBrush(QColor(CANVAS))
                p.drawEllipse(QPointF(hx, y_temp(t_disp(hp.temperature_f))), 3.2, 3.2)
            local = to_local(hp.start, self.timezone_name)
            t_lbl = local.strftime("%a %I %p").lstrip("0").replace(" 0", " ") if local else "—"
            temp_lbl = "—" if hp.temperature_f is None else f"{t_disp(hp.temperature_f):.0f}{temp_label}"
            pop_lbl = "rain —" if hp.pop_percent is None else f"rain {float(hp.pop_percent):g}%"
            box_w, box_h = 104.0, 40.0
            bx = min(max(left + 1.0, hx + 7.0), left + pw - box_w - 1.0)
            by = top + 2.0
            p.setPen(QPen(QColor(ACTIVE_BORDER), 1.0))
            p.setBrush(QColor(9, 13, 20, 236))
            p.drawRoundedRect(QRectF(bx, by, box_w, box_h), 5, 5)
            p.setFont(QFont("DejaVu Sans", 6))
            p.setPen(QColor(TEXT_PRIMARY))
            p.drawText(QRectF(bx + 6, by + 2, box_w - 10, 12), Qt.AlignLeft | Qt.AlignVCenter, t_lbl)
            p.setPen(QColor(ACCENT))
            p.drawText(QRectF(bx + 6, by + 14, box_w - 10, 12), Qt.AlignLeft | Qt.AlignVCenter, temp_lbl)
            p.setPen(QColor("#7db8ee"))
            p.drawText(QRectF(bx + 6, by + 26, box_w - 10, 12), Qt.AlignLeft | Qt.AlignVCenter, pop_lbl)
        p.end()


class MetricBadge(QLabel):
    """Generic colored metric pill (used by AQI / UV / pressure badges)."""

    def __init__(self, parent=None, text: str = ""):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)

    def set_metric(self, text: str, color_hex: str = ACCENT) -> None:
        self.setText(text)
        self.setStyleSheet(
            f"background: {_hex_rgba(color_hex, 34)}; color: {color_hex}; "
            f"border: 1px solid {_hex_rgba(color_hex, 140)}; border-radius: 9px; "
            "padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.5px;"
        )


class AqiBadge(MetricBadge):
    """Color-coded US AQI pill (Good / Moderate / Unhealthy / ...)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("aqiBadge")
        self.set_aqi(None)

    @staticmethod
    def category(value) -> tuple[str, str]:
        if value is None:
            return "Good", "#8fa4ba"
        v = float(value)
        if v <= 50:
            return "Good", "#22c55e"
        if v <= 100:
            return "Moderate", "#facc15"
        if v <= 150:
            return "Unhealthy for sensitive groups", "#fb923c"
        if v <= 200:
            return "Unhealthy", "#ef4444"
        if v <= 300:
            return "Very unhealthy", "#c084fc"
        return "Hazardous", "#e879f9"

    def set_aqi(self, value) -> None:
        if value is None:
            self.set_metric("AQI —", "#647992")
            self.setToolTip("Air quality data is not available.")
            return
        label, color = self.category(value)
        self.set_metric(f"AQI {int(float(value))} · {label}", color)
        self.setToolTip(f"US Air Quality Index {int(float(value))} — {label}")


class UvBadge(MetricBadge):
    """UV severity badge (Low / Moderate / High / Very high / Extreme)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("uvBadge")
        self.set_uv(None)

    @staticmethod
    def category(value) -> tuple[str, str]:
        if value is None:
            return "—", "#647992"
        v = float(value)
        if v < 3:
            return "Low", "#22c55e"
        if v < 6:
            return "Moderate", "#facc15"
        if v < 8:
            return "High", "#fb923c"
        if v < 11:
            return "Very high", "#ef4444"
        return "Extreme", "#e879f9"

    def set_uv(self, value) -> None:
        if value is None:
            self.set_metric("UV —", "#647992")
            self.setToolTip("UV index is not available.")
            return
        label, color = self.category(value)
        self.set_metric(f"UV {float(value):g} · {label}", color)
        self.setToolTip(f"UV index {float(value):g} — {label}")


class PressureTrendBadge(MetricBadge):
    """Barometric trend pill with directional arrow."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("pressureTrendBadge")
        self.arrow = "→"
        self.direction = "steady"
        self.set_trend(None)

    def set_trend(self, delta, unit: str = "inHg") -> None:
        if delta is None:
            self.arrow, self.direction = "→", "unknown"
            self.set_metric("Pressure —", "#647992")
            self.setToolTip("Pressure trend needs successive readings; none is invented.")
            return
        try:
            d = float(delta)
        except (TypeError, ValueError):
            d = 0.0
        if d > 0:
            self.arrow, self.direction, color = "▲", "rising", "#22c55e"
        elif d < 0:
            self.arrow, self.direction, color = "▼", "falling", "#fb923c"
        else:
            self.arrow, self.direction, color = "→", "steady", "#94a8c0"
        self.set_metric(f"{self.arrow} Pressure {self.direction}", color)
        self.setToolTip(f"Pressure {self.direction} by {d:+.2f} {unit}")


class TempRangeBar(QWidget):
    """Compact multi-day temperature range track with a marker for the day high."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lo: float | None = None
        self.hi: float | None = None
        self.value: float | None = None
        self.setFixedHeight(8)
        self.setMinimumWidth(60)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("Daily temperature range bar")

    def set_range(self, lo: float | None, hi: float | None, value: float | None = None,
                  unit: str = "F") -> None:
        self.lo, self.hi, self.value = lo, hi, value
        if value is not None and lo is not None and hi is not None:
            self.setToolTip(f"Range {lo:.0f}–{hi:.0f}°{unit} · this period {value:.0f}°{unit}")
        elif value is not None:
            self.setToolTip(f"Temperature {value:.0f}°{unit}")
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        if w <= 4 or h <= 2:
            p.end()
            return
        y = h / 2.0
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1b2a3c"))
        p.drawRoundedRect(QRectF(0, y - 2.0, w, 4.0), 2.0, 2.0)
        if self.value is None:
            p.end()
            return
        lo = self.lo if self.lo is not None else self.value
        hi = self.hi if self.hi is not None else self.value
        span = max(1e-3, hi - lo)
        frac = max(0.0, min(1.0, (self.value - lo) / span)) if self.hi is not None and self.lo is not None else 0.5
        x = max(3.0, min(w - 3.0, 3.0 + (w - 6.0) * frac))
        if self.hi is not None and self.lo is not None and hi > lo:
            grad = QLinearGradient(0, 0, w, 0)
            grad.setColorAt(0.0, QColor("#38bdf8"))
            grad.setColorAt(0.55, QColor(ACCENT))
            grad.setColorAt(1.0, QColor(SEVERE_AMBER))
            p.setBrush(QBrush(grad))
            p.drawRoundedRect(QRectF(2, y - 2.0, max(4.0, w - 4.0), 4.0), 2.0, 2.0)
        p.setPen(QPen(QColor(CANVAS), 1.4))
        p.setBrush(QColor(TEXT_PRIMARY))
        p.drawEllipse(QPointF(x, y), 3.4, 3.4)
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
