"""Compact tracked storm-cell detail card for Radar Room."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from ..contracts import StormCellTrack
from .theme import MUTED, TEXT_PRIMARY, TEXT_SECONDARY
from .widgets import Pill


def _compass8(deg: float) -> str:
    names = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    idx = int(((float(deg) % 360.0) + 22.5) // 45.0) % 8
    return names[idx]


def _tone_for_peak(peak_dbz: float) -> str:
    if peak_dbz >= 55:
        return "red"
    if peak_dbz >= 45:
        return "amber"
    return "teal"


class CellDetailCard(QFrame):
    """Small non-intrusive card with details for one tracked storm cell."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("cardAlt")
        self.setSizePolicy(self.sizePolicy().Policy.Preferred, self.sizePolicy().Policy.Maximum)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 9)
        lay.setSpacing(4)
        self.pill = Pill("TRACKED CELL", "teal")
        lay.addWidget(self.pill, 0, Qt.AlignLeft)
        self.title_label = QLabel("No cell selected")
        self.title_label.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 12px; font-weight: 700;")
        self.title_label.setWordWrap(True)
        lay.addWidget(self.title_label)
        self.meta_label = QLabel("")
        self.meta_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        self.meta_label.setWordWrap(True)
        lay.addWidget(self.meta_label)
        self.note_label = QLabel("Automated cell tracking. Cones are guidance, not official warnings.")
        self.note_label.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        self.note_label.setWordWrap(True)
        lay.addWidget(self.note_label)
        self.cell: StormCellTrack | None = None
        self.setVisible(False)

    def set_cell(self, cell: StormCellTrack, place_label: str = "") -> None:
        self.cell = cell
        peak = float(getattr(cell, "peak_dbz", 0.0) or 0.0)
        self.pill.set_state(f"{peak:.0f} dBZ", _tone_for_peak(peak))
        self.title_label.setText(f"{cell.cell_id or 'Cell'} · tracked storm cell")
        eta = "—" if cell.eta_minutes is None else f"{float(cell.eta_minutes):.0f} min"
        approach = "—" if cell.closest_approach_nm is None else f"{float(cell.closest_approach_nm):.1f} nm"
        where = f" relative to {place_label}" if place_label else ""
        self.meta_label.setText(
            f"{float(cell.centroid_lat):.3f}, {float(cell.centroid_lon):.3f}\n"
            f"Echo top {float(cell.echo_top_km):.1f} km MSL\n"
            f"Motion {_compass8(cell.heading_deg)} ({float(cell.heading_deg) % 360:.0f}°) "
            f"at {float(cell.speed_mph):.0f} mph\n"
            f"ETA {eta}{where} · Closest approach {approach}"
        )
        self.setVisible(True)

    def clear(self) -> None:
        self.cell = None
        self.title_label.setText("No cell selected")
        self.meta_label.setText("")
        self.setVisible(False)
