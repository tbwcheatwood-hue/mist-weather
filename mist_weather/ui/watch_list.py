"""Multi-city watch list dialog: compares saved locations side by side."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..contracts import AppMode
from .theme import ACCENT, BORDER_HAIRLINE, PANEL, TEXT_PRIMARY, TEXT_SECONDARY


class _CompareSignals(QObject):
    done = Signal(object)


class _CompareJob(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = _CompareSignals()

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as exc:  # noqa: BLE001
            result = {"error": str(exc), "rows": []}
        try:
            self.signals.done.emit(result)
        except RuntimeError:
            pass


class WatchListDialog(QDialog):
    """Non-modal comparison table for saved (non-sample) locations."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._jobs: set[_CompareJob] = set()
        self._busy = False
        self._generation = 0
        self._rows: list[dict[str, Any]] = []
        self.setObjectName("watchListDialog")
        self.setWindowTitle("Location Watch List")
        self.setModal(False)
        self.resize(760, 440)
        self.setStyleSheet(
            f"QDialog#watchListDialog {{ background: {PANEL}; }}"
            f" QLabel {{ color: {TEXT_PRIMARY}; }}"
            f" QTableWidget {{ background: #0d1622; color: {TEXT_PRIMARY};"
            f" border: 1px solid {BORDER_HAIRLINE}; gridline-color: {BORDER_HAIRLINE}; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)
        head = QHBoxLayout()
        title = QLabel("LOCATION WATCH LIST")
        title.setObjectName("sectionTitle")
        head.addWidget(title)
        head.addStretch(1)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setProperty("role", "primary")
        self.refresh_btn.clicked.connect(self.refresh)
        head.addWidget(self.refresh_btn)
        close_btn = QPushButton("Close")
        close_btn.setProperty("role", "ghost")
        close_btn.clicked.connect(self.close)
        head.addWidget(close_btn)
        lay.addLayout(head)
        self.summary_label = QLabel("Saved locations are compared here. Select Refresh to load weather.")
        self.summary_label.setObjectName("muted")
        self.summary_label.setWordWrap(True)
        lay.addWidget(self.summary_label)
        self.table = QTableWidget(0, 5)
        self.table.setObjectName("watchListTable")
        self.table.setHorizontalHeaderLabels(["Location", "Temp", "Condition", "Alerts", "Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2, 3, 4):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        lay.addWidget(self.table, 1)
        self._populate(self._initial_rows())

    def _locations(self) -> list:
        out = []
        seen: set[str] = set()
        for loc in list(getattr(self.state, "saved_locations", None) or []):
            lid = str(getattr(loc, "id", "") or "")
            if not lid or lid in seen or getattr(loc, "is_sample", False) or getattr(loc, "sample", False):
                continue
            seen.add(lid)
            out.append(loc)
        return out

    def _initial_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        snapshots = getattr(self.state, "snapshots", None) or getattr(self.state, "_place_snapshots", None) or {}
        active_id = getattr(getattr(self.state, "place", None), "id", "")
        for loc in self._locations():
            lid = getattr(loc, "id", "")
            snap = snapshots.get(lid) if isinstance(snapshots, dict) else None
            if snap is None and lid == active_id:
                snap = getattr(self.state, "snapshot", None)
            temp = condition = "—"
            alerts_text = "—"
            status = "Not loaded"
            if snap is not None:
                cur = getattr(snap, "current", None)
                if cur is not None and getattr(cur, "temperature_f", None) is not None:
                    temp = f"{float(cur.temperature_f):.0f}°F"
                    condition = str(getattr(cur, "text_description", "") or "—")
                elif getattr(snap, "hourly", None):
                    first = snap.hourly[0]
                    if getattr(first, "temperature_f", None) is not None:
                        temp = f"{float(first.temperature_f):.0f}°F"
                    condition = str(getattr(first, "short_forecast", "") or "—")
                alerts = getattr(self.state, "alerts", None) if lid == active_id else None
                if alerts is not None:
                    alerts_text = str(len(alerts.current_alerts()))
                status = str(getattr(snap, "mode", "loaded") or "loaded").upper()
            rows.append({
                "id": lid, "name": getattr(loc, "label", None) or getattr(loc, "name", lid),
                "temp": temp, "condition": condition, "alerts": alerts_text, "status": status,
                "lat": float(getattr(loc, "lat", 0.0) or 0.0),
                "lon": float(getattr(loc, "lon", 0.0) or 0.0),
            })
        return rows

    def _populate(self, rows: list[dict[str, Any]]) -> None:
        self._rows = list(rows or [])
        self.table.setRowCount(len(self._rows))
        for r, row in enumerate(self._rows):
            values = [row.get("name", ""), row.get("temp", "—"), row.get("condition", "—"),
                      row.get("alerts", "—"), row.get("status", "—")]
            for c, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if c == 0:
                    item.setForeground(self.palette().text().color())
                self.table.setItem(r, c, item)
        self._update_summary()

    def _update_summary(self) -> None:
        if not self._rows:
            self.summary_label.setText("No saved locations yet. Add places with Manage to compare them.")
            self.summary_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
            return
        temps: list[tuple[float, str]] = []
        most_alerts: tuple[int, str] | None = None
        for row in self._rows:
            try:
                temps.append((float(str(row.get("temp", "")).replace("°F", "").replace("—", "nan")), row["name"]))
            except ValueError:
                pass
            try:
                count = int(str(row.get("alerts", "0")))
            except ValueError:
                count = 0
            if count > 0 and (most_alerts is None or count > most_alerts[0]):
                most_alerts = (count, row["name"])
        parts: list[str] = []
        if len(temps) >= 2:
            warm = max(temps, key=lambda t: t[0])
            cool = min(temps, key=lambda t: t[0])
            parts.append(f"Warmest: {warm[1]} ({warm[0]:.0f}°F) · Coolest: {cool[1]} ({cool[0]:.0f}°F)")
        if most_alerts is not None:
            parts.append(f"Most alerts: {most_alerts[1]} ({most_alerts[0]})")
        if not parts:
            parts.append(f"{len(self._rows)} saved location(s) shown.")
        self.summary_label.setText(" · ".join(parts))
        self.summary_label.setStyleSheet(f"color: {ACCENT};")

    def refresh(self) -> None:
        """Fetch weather for every saved location away from the UI thread."""
        if self._busy:
            return
        locs = self._locations()
        if not locs:
            self._populate([])
            return
        provider = getattr(self.state, "provider", None)
        if provider is None or not callable(getattr(provider, "fetch_weather", None)):
            self._populate(self._initial_rows())
            return
        offline = bool(getattr(self.state, "offline", False))
        active_id = getattr(getattr(self.state, "place", None), "id", "")
        mode = getattr(self.state, "app_mode", AppMode.LIVE)

        def work():
            rows: list[dict[str, Any]] = []
            for loc in locs:
                try:
                    place = loc.to_place() if hasattr(loc, "to_place") else loc
                    bundle = provider.fetch_weather(place, offline=offline)
                    snap = getattr(bundle, "snapshot", None)
                    temp = condition = "—"
                    alerts_text = "—"
                    status = "Unavailable"
                    if snap is not None:
                        cur = getattr(snap, "current", None)
                        if cur is not None and getattr(cur, "temperature_f", None) is not None:
                            temp = f"{float(cur.temperature_f):.0f}°F"
                            condition = str(getattr(cur, "text_description", "") or "—")
                        elif getattr(snap, "hourly", None):
                            first = snap.hourly[0]
                            if getattr(first, "temperature_f", None) is not None:
                                temp = f"{float(first.temperature_f):.0f}°F"
                            condition = str(getattr(first, "short_forecast", "") or "—")
                        status = "Offline" if offline else str(getattr(snap, "mode", "live") or "live").upper()
                        feed = getattr(bundle, "alerts", None)
                        if feed is not None:
                            alerts_text = str(len(feed.current_alerts())) if hasattr(feed, "current_alerts") else str(len(getattr(feed, "alerts", []) or []))
                    rows.append({
                        "id": getattr(loc, "id", ""), "name": getattr(loc, "label", None) or getattr(loc, "name", ""),
                        "temp": temp, "condition": condition, "alerts": alerts_text, "status": status,
                    })
                except Exception as exc:  # noqa: BLE001
                    rows.append({
                        "id": getattr(loc, "id", ""), "name": getattr(loc, "label", None) or getattr(loc, "name", ""),
                        "temp": "—", "condition": "—", "alerts": "—",
                        "status": f"Unavailable: {exc}"[:60],
                    })
            return {"rows": rows, "_active": active_id, "_mode": str(mode)}

        self._generation += 1
        job = _CompareJob(work)
        job._audit_generation = self._generation
        self._jobs.add(job)
        self._busy = True
        self.refresh_btn.setEnabled(False)
        self.summary_label.setText("Refreshing saved locations…")
        job.signals.done.connect(lambda result, j=job: self._finish(j, result))
        QThreadPool.globalInstance().start(job)

    def _finish(self, job: _CompareJob, result: Any) -> None:
        self._jobs.discard(job)
        if getattr(job, "_audit_generation", self._generation) != self._generation:
            return
        self._busy = False
        try:
            self.refresh_btn.setEnabled(True)
        except RuntimeError:
            return
        if not isinstance(result, dict):
            result = {"rows": []}
        rows = list(result.get("rows") or [])
        if result.get("error") and not rows:
            self.summary_label.setText(f"Comparison unavailable: {result['error']}")
            return
        self._populate(rows)

    def closeEvent(self, event) -> None:
        # Invalidate in-flight comparisons so late worker results never touch
        # widgets after the dialog is closed.
        self._generation += 1
        self._busy = False
        self._jobs.clear()
        super().closeEvent(event)


__all__ = ["WatchListDialog"]


def watch_points(state: Any) -> list[dict[str, Any]]:
    """Return saved, non-sample watch-list locations as plain point dicts.

    Used by alert polygon intersection, storm-cell ETA and lightning-jump rules.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for loc in list(getattr(state, "saved_locations", None) or []):
        lid = str(getattr(loc, "id", "") or "")
        if not lid or lid in seen or getattr(loc, "is_sample", False) or getattr(loc, "sample", False):
            continue
        seen.add(lid)
        try:
            lat = float(getattr(loc, "lat", 0.0) or 0.0)
            lon = float(getattr(loc, "lon", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        out.append({
            "id": lid,
            "name": getattr(loc, "label", None) or getattr(loc, "name", None) or lid,
            "lat": lat,
            "lon": lon,
        })
    return out
