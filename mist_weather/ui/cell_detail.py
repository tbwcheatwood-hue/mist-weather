"""Compact tracked storm-cell detail card for Radar Room."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout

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

    openInStormLab = Signal(object)   # StormCellTrack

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
        self.metrics_label = QLabel("")
        self.metrics_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        self.metrics_label.setWordWrap(True)
        lay.addWidget(self.metrics_label)
        self.impacts_label = QLabel("")
        self.impacts_label.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        self.impacts_label.setWordWrap(True)
        lay.addWidget(self.impacts_label)
        self.open_button = QPushButton("Open in 3D Storm Lab")
        self.open_button.setProperty("role", "ghost")
        self.open_button.setToolTip("Open this tracked storm cell in the 3D Storm Lab volume view.")
        self.open_button.clicked.connect(self._emit_open)
        lay.addWidget(self.open_button)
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
        parts = [f"VIL {float(getattr(cell, 'vil', 0.0) or 0.0):.0f} kg/m²"]
        mesh = getattr(cell, "mesh_in", None)
        if mesh is not None:
            parts.append(f"MESH {float(mesh):.1f} in")
        shear = getattr(cell, "gate_to_gate_shear_kt", None)
        if shear is not None:
            parts.append(f"Gate-to-gate shear {float(shear):.0f} kt")
        if getattr(cell, "cc_drop", False):
            parts.append("CC drop (TDS)")
        min_cc = getattr(cell, "min_cc", None)
        if min_cc is not None:
            parts.append(f"min CC {float(min_cc):.2f}")
        rate = float(getattr(cell, "lightning_jump_rate", 0.0) or 0.0)
        if rate > 0 or getattr(cell, "lightning_jump_flag", False):
            parts.append(f"Lightning {rate:.1f}/min" + (" · JUMP" if getattr(cell, "lightning_jump_flag", False) else ""))
        self.metrics_label.setText(" · ".join(parts))
        impacts = list(getattr(cell, "watch_impacts", None) or [])
        lines = []
        for w in impacts:
            if getattr(w, "eta_minutes", None) is not None:
                lines.append(f"Watch list: {w.location_name or w.location_id} in {float(w.eta_minutes):.0f} min")
        self.impacts_label.setText("\n".join(lines))
        self.impacts_label.setVisible(bool(lines))
        self.setVisible(True)

    def _emit_open(self) -> None:
        if self.cell is not None:
            self.openInStormLab.emit(self.cell)

    def clear(self) -> None:
        self.cell = None
        self.title_label.setText("No cell selected")
        self.meta_label.setText("")
        self.metrics_label.setText("")
        self.impacts_label.setText("")
        self.setVisible(False)
