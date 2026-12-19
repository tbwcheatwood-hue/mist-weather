"""Shared native widgets: brand mark, pills, shared timeline cursor."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QWidget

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
        if event.key() == Qt.Key_Left:
            self.frameRequested.emit(max(0, self.state.cursor.index - 1))
            return
        if event.key() == Qt.Key_Right:
            self.frameRequested.emit(min(len(self.state.cursor.frames) - 1, self.state.cursor.index + 1))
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
