"""Storm Lab: live NEXRAD and historical replay volumes, slices, inspector and fallback.

Layout mirrors the atmospheric workstation: a command header with the radar
station and sweep selector, a viewport with tactical overlays, and a bottom
control deck (threshold, cut-plane, camera presets, colorbar and transport).
"""
from __future__ import annotations

import os
import time
import uuid

from datetime import date, datetime, timedelta, timezone

from PySide6.QtCore import QDate, QObject, QPointF, QRunnable, QThreadPool, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ...contracts import (
    QUALITY_LABELS,
    AppMode,
    LightningStrike,
    LiveVolumeScan,
    RadarFrameRef,
    RadarSite,
    StormCellTrack,
    TimelineCursor,
    VolumeSample,
)
from ...radar.colormap import (
    PRODUCT_REFLECTIVITY,
    PRODUCT_VELOCITY,
    colorbar_stops_for_product,
    legend_ticks_for_product,
    product_title_units,
    radar_product,
)
from ...radar.pack import StormPack, sample_volume
from ...radar.storm_cells import StormCellTracker
from ...util import format_utc
from ..theme import (
    ACCENT,
    ACCENT_WASH,
    BORDER_HAIRLINE,
    PANEL,
    PANEL_SHEEN_BOTTOM,
    SEVERE_AMBER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    role,
    tone,
)
from ..widgets import Card, Pill, populate_location_combo, select_state_location

try:  # PySide6 is a hard dependency, but keep a clear error if OpenGL modules are absent.
    from ...render.gl_volume import VolumeRenderWidget
except Exception:  # pragma: no cover - only on a broken Qt install
    VolumeRenderWidget = None  # type: ignore

from ...render.fallback import FallbackSliceWidget


class _ReflowRows(QWidget):
    """Container that wraps its children into independent rows when width is tight."""

    def __init__(self, parent=None, *, h_spacing: int = 6, v_spacing: int = 6):
        super().__init__(parent)
        self._items: list[QWidget] = []
        self._h = int(h_spacing)
        self._v = int(v_spacing)
        self._sig: tuple | None = None
        self._busy = False
        self._rows_layout = QVBoxLayout(self)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(self._v)
        self._rows: list[QHBoxLayout] = []
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

    def add(self, widget: QWidget | None) -> None:
        if widget is None:
            return
        self._items.append(widget)
        self._reflow(force=True)

    def refresh(self) -> None:
        self._reflow(force=True)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reflow()

    def _clear_rows(self) -> None:
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            lay = item.layout()
            if lay is not None:
                while lay.count():
                    li = lay.takeAt(0)
                    w = li.widget()
                    if w is not None:
                        w.setParent(self)
                        w.hide()
            else:
                w = item.widget()
                if w is not None:
                    w.setParent(self)
                    w.hide()
        self._rows = []

    def _reflow(self, force: bool = False) -> None:
        if self._busy:
            return
        width = max(1, self.width())
        rows: list[list[QWidget]] = []
        cur: list[QWidget] = []
        used = 0
        for w in self._items:
            if bool(w.property("reflow_hidden")):
                continue
            need = max(24, min(int(w.sizeHint().width()), 230))
            if cur and used + need + self._h > width:
                rows.append(cur)
                cur = []
                used = 0
            cur.append(w)
            used += need + self._h
        if cur:
            rows.append(cur)
        sig = tuple(tuple(id(w) for w in row) for row in rows)
        if not force and sig == self._sig:
            return
        self._sig = sig
        self._busy = True
        try:
            self._clear_rows()
            for row in rows:
                row_lay = QHBoxLayout()
                row_lay.setContentsMargins(0, 0, 0, 0)
                row_lay.setSpacing(self._h)
                for w in row:
                    w.setParent(self)
                    row_lay.addWidget(w)
                    w.show()
                row_lay.addStretch(1)
                self._rows_layout.addLayout(row_lay)
                self._rows.append(row_lay)
            for w in self._items:
                if bool(w.property("reflow_hidden")):
                    if w.parent() is None:
                        w.setParent(self)
                    w.hide()
        finally:
            self._busy = False
        self.updateGeometry()


class ColorbarWidget(QWidget):
    """Full-width 10-75 dBZ dark-mode gradient bar with tick labels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(26)
        self.setMaximumHeight(28)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._threshold: float | None = None
        self._product = PRODUCT_REFLECTIVITY

    def set_product(self, product: str) -> None:
        self._product = radar_product(product)
        self.update()

    def product(self) -> str:
        return self._product

    def set_threshold(self, dbz: float | None) -> None:
        self._threshold = dbz
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        bar_h = 11.0
        x0 = 4.0
        bw = max(20.0, w - 8.0)
        stops = colorbar_stops_for_product(self._product)
        ticks = legend_ticks_for_product(self._product)
        _, units = product_title_units(self._product)
        lo_val, hi_val = stops[0][0], stops[-1][0]
        grad = QLinearGradient(x0, 0, x0 + bw, 0)
        for value, hex_color in stops:
            t = (value - lo_val) / max(1e-6, hi_val - lo_val)
            grad.setColorAt(max(0.0, min(1.0, t)), QColor(hex_color))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(x0, 1.0, bw, bar_h), 2.5, 2.5)
        f = QFont(); f.setPointSize(7); f.setBold(True); p.setFont(f)
        p.setPen(QColor(TEXT_MUTED))
        for tick in ticks:
            t = (tick - lo_val) / max(1e-6, hi_val - lo_val)
            tx = x0 + max(0.0, min(1.0, t)) * bw
            label = f"{tick} {units}" if self._product != PRODUCT_VELOCITY else (f"{tick} {units}" if tick == 0 else str(tick))
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(label)
            lx = max(0.0, min(w - tw - 1.0, tx - tw / 2.0))
            p.drawText(QPointF(lx, h - 3.0), label)
        if (self._product != PRODUCT_VELOCITY and self._threshold is not None
                and lo_val <= self._threshold <= hi_val):
            t = (self._threshold - lo_val) / (hi_val - lo_val)
            tx = x0 + t * bw
            p.setPen(QColor("#eef4fb"))
            p.drawLine(QRectF(tx, 0.0, 0.0, bar_h + 1.0).topLeft(),
                       QRectF(tx, 0.0, 0.0, bar_h + 1.0).bottomLeft())
        p.end()


class StormInspector(QFrame):
    """Text route to the 3D sample: value, height, scan time, basis and source."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._product = PRODUCT_REFLECTIVITY
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 8, 14, 8)
        lay.setSpacing(18)

        left = QVBoxLayout()
        left.setSpacing(1)
        top = QHBoxLayout()
        top.setSpacing(8)
        cap = QLabel("DATA INSPECTOR")
        cap.setObjectName("sectionTitle")
        top.addWidget(cap)
        top.addStretch(1)
        self.quality_pill = Pill("NO SELECTION", "muted")
        top.addWidget(self.quality_pill)
        left.addLayout(top)
        self.title_label = QLabel("Select a point on the slice")
        self.title_label.setStyleSheet("font-size: 12px; font-weight: 700;")
        left.addWidget(self.title_label)
        self.value_label = QLabel("— dBZ")
        self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 750; color: {TEXT_PRIMARY};")
        left.addWidget(self.value_label)
        self.meta_label = QLabel("")
        self.meta_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        self.meta_label.setWordWrap(True)
        left.addWidget(self.meta_label)
        left.addStretch(1)
        lay.addLayout(left, 0)

        right = QVBoxLayout()
        right.setSpacing(3)
        self.derivation_label = QLabel("")
        self.derivation_label.setWordWrap(True)
        self.derivation_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.derivation_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        right.addWidget(self.derivation_label)
        self.source_label = QLabel("")
        self.source_label.setWordWrap(True)
        self.source_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.source_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        right.addWidget(self.source_label)
        right.addStretch(1)
        lay.addLayout(right, 1)

    def set_product(self, product: str) -> None:
        new = radar_product(product)
        if new == self._product:
            return
        self._product = new
        if self.quality_pill.text().strip() in {"NO SELECTION", "OUTSIDE COVERAGE"} or self.value_label.text().startswith("—"):
            self.set_hint()

    def product(self) -> str:
        return self._product

    def set_hint(self) -> None:
        title, units = product_title_units(self._product)
        self.quality_pill.set_state("NO SELECTION", "muted")
        self.title_label.setText("Select a point on the slice")
        self.value_label.setText(f"— {units}")
        self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 750; color: {TEXT_PRIMARY};")
        self.meta_label.setText("Click the lit vertical slice to inspect value, height, scan time and quality. Drag the amber base line to move the slice.")
        self.derivation_label.setText(
            "Quality is carried through the whole pipeline. Measured = a radar gate occupies that voxel. "
            "Estimated by gridding = the mean of neighbouring gates, with no gate at that voxel. "
            "Outside coverage = unknown space, never clear air."
        )
        self.source_label.setText(f"{title} in {units}. Height is km above mean sea level. " + QUALITY_LABELS[0] + " is shown blank.")

    def set_missing(self, frame_ref) -> None:
        self.quality_pill.set_state("FRAME MISSING", "red")
        self.title_label.setText("No observation at this time")
        self.value_label.setText("No value")
        self.value_label.setStyleSheet("font-size: 22px; font-weight: 700; color: #ffb3b3;")
        self.meta_label.setText(
            f"Shared cursor: {frame_ref.label} UTC · {frame_ref.frame_id}. The previous scan is cleared, not kept as current."
        )
        self.derivation_label.setText(frame_ref.reason or "This frame is not in the offline pack. MIST does not fill the gap.")
        self.source_label.setText(f"Source ID: {frame_ref.source_id or frame_ref.frame_id} · not bundled in this compact pack.")

    def set_sample(self, sample: VolumeSample, frame_ref) -> None:
        title, units = product_title_units(self._product)
        if sample.dbz is None:
            self.quality_pill.set_state("OUTSIDE COVERAGE", "muted")
            self.title_label.setText("Outside sampled coverage")
            self.value_label.setText("No value")
            self.value_label.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {TEXT_SECONDARY};")
        elif sample.quality == "measured_gate":
            self.quality_pill.set_state("MEASURED AT RADAR GATE", "live")
            self.title_label.setText(f"{title} at a radar gate")
            self.value_label.setText(f"{sample.dbz:.1f} {units}")
            self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 750; color: {TEXT_PRIMARY};")
        else:
            self.quality_pill.set_state("ESTIMATED BY GRIDDING", "amber")
            self.title_label.setText(f"{title} from a gridded estimate")
            self.value_label.setText(f"{sample.dbz:.1f} {units}")
            self.value_label.setStyleSheet(f"font-size: 24px; font-weight: 750; color: {SEVERE_AMBER};")
        stamp = format_utc(sample.scan_time, "%Y-%m-%d %H:%M:%S UTC")
        station = ""
        fid = sample.frame_id or ""
        if fid.startswith(("live-", "archive-")) and len(fid.split("-")) > 1:
            station = fid.split("-")[1]
        site_note = f"{station} site" if station and station != "KTLX" else "KTLX 369 m site"
        self.meta_label.setText(
            f"{sample.lat:.4f}°N, {abs(sample.lon):.4f}°W · height {sample.z_km:.1f} km MSL\n"
            f"Scan: {stamp} · {sample.quality_label} · {getattr(frame_ref, 'label', '')}"
        )
        self.derivation_label.setText("How this value is derived: " + sample.derivation)
        contrib = f" · contributing scan {sample.contributing_scan}" if sample.contributing_scan else ""
        self.source_label.setText(
            f"Source ID: {sample.source_id or sample.frame_id}{contrib} · units {units} · heights km MSL (4/3-Earth beam model, {site_note})."
        )


class _LiveSignals(QObject):
    done = Signal(object)
    error = Signal(str, str)


class _LiveWorker(QRunnable):
    def __init__(self, code: str, station: str, loader):
        super().__init__()
        self.code = code
        self.station = station
        self.loader = loader
        self.signals = _LiveSignals()

    def run(self) -> None:
        try:
            scan = self.loader(self.station)
        except Exception as exc:  # noqa: BLE001 - reported to the UI thread
            try:
                self.signals.error.emit(self.code, str(exc))
            except RuntimeError:
                pass
        else:
            try:
                self.signals.done.emit((self.code, self.station, scan))
            except RuntimeError:
                pass


class _ArchiveListSignals(QObject):
    done = Signal(str, str, object)
    error = Signal(str, str, str)


class _ArchiveListWorker(QRunnable):
    """List archived scans off the UI thread (no UI access from the worker)."""

    def __init__(self, generation: int, station: str, day_text: str, day):
        super().__init__()
        self.generation = generation
        self.station = station
        self.day_text = day_text
        self.day = day
        self.signals = _ArchiveListSignals()

    def run(self) -> None:
        try:
            from ...radar import archive
            entries = archive.list_archive_volumes(self.station, self.day)
        except Exception as exc:  # noqa: BLE001 - reported on the UI thread
            try:
                self.signals.error.emit(str(self.generation), self.station, str(exc))
            except RuntimeError:
                pass
        else:
            try:
                self.signals.done.emit(str(self.generation), self.station, list(entries))
            except RuntimeError:
                pass


class ArchiveDialog(QDialog):
    """Pick a station and UTC date, list archived Level II scans, load one."""

    loadRequested = Signal(str, str)

    def __init__(self, sites=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load archived NEXRAD scan")
        self.setMinimumWidth(430)
        self._sites = list(sites or [])
        self._entries: list = []
        self._workers: dict[int, _ArchiveListWorker] = {}
        self._generation = 0
        self._loading = False
        self._closed = False

        lay = QVBoxLayout(self)
        intro = QLabel("Load a past Level II reflectivity volume from NOAA's public S3 archive. Archived scans are historical replay, never live data.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        form = QFormLayout()
        self.station_combo = QComboBox()
        self.station_combo.setEditable(True)
        self.station_combo.setInsertPolicy(QComboBox.NoInsert)
        self.station_combo.setToolTip("Radar station: nearest sites are listed; type any 4-letter WSR-88D id such as KTLX.")
        seen: set[str] = set()
        for site in self._sites:
            sid = str(site.station_id or "").upper()
            if sid and sid not in seen:
                seen.add(sid)
                self.station_combo.addItem(f"{sid} · {site.name}", sid)
        if not seen:
            self.station_combo.addItem("KTLX · Oklahoma City", "KTLX")
        form.addRow("Radar station", self.station_combo)

        yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
        self.date_edit = QDateEdit()
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDisplayFormat("yyyy-MM-dd")
        self.date_edit.setDate(QDate(yesterday.year, yesterday.month, yesterday.day))
        self.date_edit.setMinimumDate(QDate(yesterday.year, yesterday.month, yesterday.day).addDays(-30))
        self.date_edit.setMaximumDate(QDate(yesterday.year, yesterday.month, yesterday.day))
        self.date_edit.setToolTip("UTC date of the archived volume (yesterday or up to 30 days back).")
        form.addRow("UTC date", self.date_edit)
        lay.addLayout(form)

        row = QHBoxLayout()
        self.find_btn = QPushButton("Find scans")
        self.find_btn.setProperty("role", "ghost")
        self.find_btn.clicked.connect(self.find_scans)
        row.addWidget(self.find_btn)
        self.status_label = QLabel("Choose a station and date, then press Find scans.")
        self.status_label.setObjectName("small")
        self.status_label.setWordWrap(True)
        row.addWidget(self.status_label, 1)
        lay.addLayout(row)

        self.scan_list = QListWidget()
        self.scan_list.setMinimumHeight(160)
        self.scan_list.setToolTip("Archived scans for that station and day, oldest first.")
        self.scan_list.currentRowChanged.connect(self._on_row_changed)
        self.scan_list.itemDoubleClicked.connect(lambda _item: self._emit_load())
        lay.addWidget(self.scan_list)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setProperty("role", "ghost")
        self.cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_btn)
        self.load_btn = QPushButton("Load selected scan")
        self.load_btn.setEnabled(False)
        self.load_btn.clicked.connect(self._emit_load)
        buttons.addWidget(self.load_btn)
        lay.addLayout(buttons)

    # ---- helpers ------------------------------------------------------
    def station_text(self) -> str:
        text = self.station_combo.currentText() or ""
        text = text.split("·", 1)[0].strip().upper()
        if " " in text:
            text = text.split()[0]
        return text

    def selected_day(self) -> date:
        qd = self.date_edit.date()
        try:
            return qd.toPython()
        except Exception:
            return date(qd.year(), qd.month(), qd.day())

    def entries(self) -> list:
        return list(self._entries)

    def selected_entry(self):
        row = self.scan_list.currentRow()
        if 0 <= row < len(self._entries):
            return self._entries[row]
        return None

    def set_station(self, station: str) -> None:
        station = str(station or "").strip().upper()
        idx = self.station_combo.findData(station)
        if idx >= 0:
            self.station_combo.setCurrentIndex(idx)
        else:
            self.station_combo.setEditText(station)

    def set_day(self, day: date) -> None:
        self.date_edit.setDate(QDate(day.year, day.month, day.day))

    # ---- listing ------------------------------------------------------
    def find_scans(self) -> None:
        station = self.station_text()
        if len(station) != 4 or not station.isalnum():
            self._set_status("Enter a 4-letter radar station id such as KTLX.", error=True)
            return
        day = self.selected_day()
        self._generation += 1
        gen = self._generation
        self._loading = True
        self._entries = []
        self.scan_list.clear()
        self.load_btn.setEnabled(False)
        self.find_btn.setEnabled(False)
        self._set_status(f"Listing {station} scans for {day.isoformat()} (UTC)…")
        worker = _ArchiveListWorker(gen, station, day.isoformat(), day)
        self._workers[gen] = worker

        def done(gen_text, _station, entries):
            try:
                self._on_list_done(int(gen_text), entries)
            except RuntimeError:
                pass

        def failed(gen_text, _station, message):
            try:
                self._on_list_error(int(gen_text), message)
            except RuntimeError:
                pass

        worker.signals.done.connect(done)
        worker.signals.error.connect(failed)
        QThreadPool.globalInstance().start(worker)

    def _on_list_done(self, gen: int, entries) -> None:
        self._workers.pop(gen, None)
        if self._closed or gen != self._generation:
            return
        self._loading = False
        self.find_btn.setEnabled(True)
        self._entries = list(entries or [])
        self.scan_list.clear()
        for entry in self._entries:
            label = entry.label if hasattr(entry, "label") else str(entry)
            item = QListWidgetItem(label)
            item.setToolTip(getattr(entry, "key", ""))
            self.scan_list.addItem(item)
        if self._entries:
            self.scan_list.setCurrentRow(len(self._entries) - 1)
            self._set_status(f"{len(self._entries)} archived scans found. Pick one and press Load.")
            self.load_btn.setEnabled(True)
        else:
            self._set_status("No archived scans found for that station and day (try another day or station).")

    def _on_list_error(self, gen: int, message: str) -> None:
        self._workers.pop(gen, None)
        if self._closed or gen != self._generation:
            return
        self._loading = False
        self.find_btn.setEnabled(True)
        self._entries = []
        self.scan_list.clear()
        self.load_btn.setEnabled(False)
        self._set_status(f"Archive listing failed: {message}", error=True)

    def _set_status(self, text: str, *, error: bool = False) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet("color: #ffb3b3;" if error else f"color: {TEXT_MUTED};")

    def _on_row_changed(self, row: int) -> None:
        self.load_btn.setEnabled(0 <= row < len(self._entries))

    def _emit_load(self) -> None:
        entry = self.selected_entry()
        if entry is None:
            return
        station = (getattr(entry, "station_id", "") or self.station_text()).upper()
        key = getattr(entry, "key", "")
        if not key:
            return
        self.loadRequested.emit(station, key)
        self.accept()

    def closeEvent(self, event) -> None:
        self._closed = True
        self._generation += 1
        super().closeEvent(event)

__all__ = ["_ReflowRows", "ColorbarWidget", "StormInspector", "_LiveSignals", "_LiveWorker", "_ArchiveListSignals", "_ArchiveListWorker", "ArchiveDialog"]
