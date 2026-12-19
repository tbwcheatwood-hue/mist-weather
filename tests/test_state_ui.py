"""End-to-end state + main-window checks on the offscreen Qt platform."""
from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from datetime import datetime, timedelta, timezone  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from mist_weather.contracts import (  # noqa: E402
    AlertFeed,
    AppMode,
    DataProvenance,
    OfficialAlert,
    SavedLocation,
)
from mist_weather.providers.places import PLACES, SAMPLE_PLACE  # noqa: E402
from mist_weather.state import AppState  # noqa: E402
from mist_weather.cli import build_parser  # noqa: E402
from mist_weather.ui.main_window import (  # noqa: E402
    LocationDialog,
    MainWindow,
    NavTabButton,
    SettingsDialog,
    TelemetryRail,
)
from mist_weather.ui.storm_lab import StormLabWorkspace  # noqa: E402
from mist_weather.ui.theme import apply_theme  # noqa: E402
from mist_weather.util import iso_utc  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    yield app


def pump(ms: int = 40) -> None:
    end = time.monotonic() + ms / 1000.0
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def wait_until(pred, timeout: float = 8.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if pred():
            return True
        time.sleep(0.015)
    return False


def test_state_run_delivers_callbacks_on_main_thread(qapp, tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    seen: list[tuple[bool, object]] = []
    errors: list[tuple[bool, str]] = []

    def work():
        worker_thread = threading.current_thread() is threading.main_thread()
        return worker_thread, 42

    def on_done(result):
        seen.append((threading.current_thread() is threading.main_thread(), result))

    def boom():
        raise RuntimeError("worker failure")

    def on_error(message):
        errors.append((threading.current_thread() is threading.main_thread(), message))

    state._run(work, on_done)
    state._run(boom, lambda _r: None, on_error)
    assert wait_until(lambda: len(seen) == 1 and len(errors) == 1, timeout=3.0)
    assert seen == [(True, (False, 42))]
    assert errors == [(True, "worker failure")]
    assert state._workers == set() and state._worker_callbacks == {}


def close_window(window: MainWindow, state: AppState) -> None:
    state._weather_token += 1
    state._ai_token += 1
    state.set_playing(False)
    window.close()
    pump(80)


def test_dry_window_demo_highlights_two_periods_and_links_source(qapp, tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        assert state.snapshot.location.sample is True
        assert state.mode_label() == "SAMPLE DATA"
        # The clearly labeled sample city is in the selector.
        labels = [window.today.place_combo.itemText(i) for i in range(window.today.place_combo.count())]
        assert any("Sample: Cedar Valley" in text and "fixture" in text for text in labels)

        window.ai_pane.submit_question("What's the driest two-hour window this afternoon?")
        assert wait_until(lambda: state.last_answer is not None and not window.ai_pane.busy_row.isVisible())
        answer = state.last_answer
        assert answer is not None
        assert answer.answer_source == "deterministic"
        assert answer.kind == "dry_window"
        assert "Lowest forecast rain chance" in answer.headline
        assert "not a guarantee" in answer.text.lower()
        assert "Sample data, not a live forecast" in answer.text
        assert len(answer.highlight_period_keys) == 2
        assert any(c.action == "open_url" for c in answer.citations)
        assert any(c.action == "show_periods" for c in answer.citations)
        assert sum(1 for c in answer.citations if c.action == "select_period") == 2

        pump(120)
        rows = window.today._row_map
        for key in answer.highlight_period_keys:
            assert key in rows
            assert rows[key].property("highlight") is True
        assert sum(1 for b in rows.values() if b.property("highlight")) == 2
        # Selecting a citation period moves the shared Today selection.
        card = window.ai_pane._answer_cards[-1]
        second = [c for c in answer.citations if c.action == "select_period"][1]
        card._open_citation(second)
        pump(80)
        assert state.selected_period_key == second.target
        assert state.workspace == "today"
        assert rows[second.target].property("selected") is True
        assert "Sample data" in window.presentation_label.text() or "SAMPLE" in state.mode_label()
    finally:
        close_window(window, state)


def test_switching_place_clears_previous_place_immediately(qapp, tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        # Put a question/answer on screen, then switch to a place with no cached data.
        window.ai_pane.submit_question("What's the driest two-hour window this afternoon?")
        assert wait_until(lambda: state.last_answer is not None and not window.ai_pane.busy_row.isVisible())
        old_answer = state.last_answer
        old_highlights = set(state.highlight_period_keys)

        state.load_place(PLACES[0])
        # Immediately after the switch: no previous snapshot, no highlights, no old rows, no old answer.
        assert state.snapshot is None and state.alerts is None
        assert state.weather_loading is True
        assert state.highlight_period_keys == set()
        assert state.last_answer is None
        assert old_answer is not None and old_answer.kind == "dry_window"
        assert old_highlights
        pump(60)
        assert window.today._row_map == {}
        body_text = " ".join(lbl.text() for lbl in window.today.body.findChildren(QLabel))
        assert "Cedar Valley" not in body_text
        assert "68°" not in body_text
        assert "Denver" in body_text or "Loading" in body_text or "unavailable" in body_text.lower()
        assert window.ai_pane._answer_cards == []
        # Let the worker finish (offline, no cache => honest unavailable state; no sample fallback).
        assert wait_until(lambda: not state.weather_loading, timeout=6.0)
        assert state.snapshot is not None
        assert state.snapshot.location.id == PLACES[0].id
        assert state.snapshot.mode != "sample"
        assert state.snapshot.forecast_status.state == "unavailable"
        assert state.snapshot.current is None
        assert state.alerts is not None and state.alerts.state == "unavailable"
    finally:
        close_window(window, state)


def test_gap_answer_citation_returns_to_scan_and_slice_in_storm_lab(qapp, tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        state.set_workspace("radar")
        state.set_cursor_index(1)  # explicit missing slot 20:16:43 UTC
        pump(150)
        assert state.cursor.current().missing is True
        assert state.frame_volume() is None
        assert window.radar.map_view.is_blank() is True

        window.ai_pane.submit_question("Why is there a gap here?")
        assert wait_until(lambda: state.last_answer is not None and not window.ai_pane.busy_row.isVisible())
        answer = state.last_answer
        assert answer is not None and answer.kind == "gap"
        assert answer.answer_source == "deterministic"
        assert "explicitly marked missing" in answer.text.lower()
        assert "does not smooth" in answer.text.lower()
        assert any(c.action == "select_scan" for c in answer.citations)
        next_scan = next(f for f in state.cursor.frames[2:] if not f.missing)
        cit = next(c for c in answer.citations if c.action == "select_scan" and c.target == next_scan.frame_id)

        card = window.ai_pane._answer_cards[-1]
        card._open_citation(cit)
        pump(220)
        assert state.workspace == "storm"
        assert state.cursor.current().frame_id == next_scan.frame_id
        assert window.storm._active_view().volume() is not None
        assert "FRAME MISSING" not in window.storm.inspector.quality_pill.text()
        # With no selection, the slice is loaded and ready to inspect.
        assert "SELECT" in window.storm.inspector.title_label.text().upper()
    finally:
        close_window(window, state)


def test_measured_value_inspector_in_storm_lab(qapp, tmp_path):
    pytest.importorskip("numpy")
    import numpy as np

    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        state.set_workspace("storm")
        state.set_cursor_index(2)
        pump(200)
        vol = state.frame_volume()
        assert vol is not None
        iz = int(round((3.0 - vol.z_min_km) / vol.dz_km))
        ys, xs = np.indices(vol.dbz.shape[1:])
        lat_grid = vol.lat_min + ys / (vol.ny - 1) * (vol.lat_max - vol.lat_min)
        lon_grid = vol.lon_min + xs / (vol.nx - 1) * (vol.lon_max - vol.lon_min)
        near = (vol.quality[iz] == 1) & (vol.dbz[iz] >= 35)
        assert np.any(near)
        d = np.where(near, (lat_grid - 35.3395) ** 2 + (lon_grid + 97.4867) ** 2, 1e9)
        iy, ix = np.unravel_index(int(np.argmin(d)), d.shape)
        lat, lon, z = float(lat_grid[iy, ix]), float(lon_grid[iy, ix]), float(vol.z_min_km + iz * vol.dz_km)
        state.set_slice_fraction((lat - vol.lat_min) / (vol.lat_max - vol.lat_min))
        state.set_selection(lat, lon, z)
        pump(120)
        assert state.selection is not None
        assert state.selection["quality"] == "measured_gate"
        assert "MEASURED AT RADAR GATE" in window.storm.inspector.quality_pill.text()
        assert "dBZ" in window.storm.inspector.value_label.text()
        assert "3.0 km MSL" in window.storm.inspector.meta_label.text()
        assert "KTLX-20130520-202058" in window.storm.inspector.source_label.text()
        # Stepping to the gap clears the old volume and old inspector value.
        state.step_cursor(-1, include_missing=True)  # 20:16:43 gap
        pump(120)
        assert window.storm._active_view().volume() is None
        assert "FRAME MISSING" in window.storm.inspector.quality_pill.text()
        assert "No value" in window.storm.inspector.value_label.text()
        assert state.selection is None
    finally:
        close_window(window, state)


def test_forced_2d_fallback_replaces_gpu_view(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_NO_3D", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    storm = StormLabWorkspace(state)
    try:
        assert storm.gl_widget is None
        assert storm._active_view() is storm.fallback_widget
        assert "2D FALLBACK" in storm.render_pill.text()
        state.set_cursor_index(2)
        pump(120)
        assert storm.fallback_widget.volume() is not None
        assert "2D QPainter" in storm.render_status.text()
        # Fallback paints without a display, and the frame is not blank.
        img = storm.fallback_widget.grab().toImage()
        assert not img.isNull() and img.width() > 300
    finally:
        state._weather_token += 1
        state._ai_token += 1
        storm.close()


def test_presentation_keeps_mode_provenance_and_timeline(qapp, tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        state.set_workspace("storm")
        state.set_presentation(True)
        pump(100)
        assert window.top_bar.isHidden()
        assert not window.ai_pane.isVisible()
        assert not window.timeline_controls.isVisible()
        assert window.presentation_bar.isVisible()
        assert window.timeline_bar.isVisible()
        assert window.storm.controls.isHidden() and window.storm.controls.isVisible() is False
        assert window.storm.inspector.isVisible()
        text = window.presentation_label.text()
        assert "MIST" in text and "SAMPLE" in text and "Sources: NOA" in text and "replay frame" in text
        # Presentation does not change the data mode or restore controls on its own.
        assert state.mode_label() == "SAMPLE DATA"
        state.set_presentation(False)
        pump(60)
        assert window.top_bar.isVisible() and window.timeline_controls.isVisible()
        assert window.ai_pane.isVisible() and window.storm.controls.isVisible()
    finally:
        close_window(window, state)


# ---------------------------------------------------------------------------
# Daily-driver shell: settings, locations, polling, notifications, CLI flags
# ---------------------------------------------------------------------------
def test_settings_dialog_round_trip_and_apply_to_state_and_timers(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_NOTIFY", "1")
    dialog = SettingsDialog(None)
    vals = dialog.values()
    assert vals["temperature_unit"] == "F" and vals["wind_unit"] == "mph"
    assert vals["poll_alerts_seconds"] == 120
    assert vals["poll_radar_seconds"] == 300
    assert vals["poll_forecast_seconds"] == 600
    assert vals["ai_enabled"] is False and vals["notify_warning"] is True
    assert vals["notify_advisories"] is False
    # Edit every group through the real widgets.
    dialog.temperature_combo.setCurrentIndex(dialog.temperature_combo.findData("C"))
    dialog.wind_combo.setCurrentIndex(dialog.wind_combo.findData("kmh"))
    dialog.pressure_combo.setCurrentIndex(dialog.pressure_combo.findData("hPa"))
    dialog.distance_combo.setCurrentIndex(dialog.distance_combo.findData("km"))
    dialog.precip_combo.setCurrentIndex(dialog.precip_combo.findData("mm"))
    dialog.poll_alerts_spin.setValue(90)
    dialog.poll_radar_spin.setValue(240)
    dialog.poll_forecast_spin.setValue(480)
    dialog.ai_enabled_check.setChecked(True)
    dialog.ai_provider_combo.setCurrentIndex(dialog.ai_provider_combo.findData("lm_studio"))
    dialog.ai_base_url_edit.setText("http://192.168.1.50:1234/v1")
    dialog.ai_model_edit.setText("qwen-test")
    dialog.ai_timeout_spin.setValue(45)
    dialog.notify_advisories_check.setChecked(True)
    dialog.minimize_to_tray_check.setChecked(True)
    vals = dialog.values()
    assert vals["temperature_unit"] == "C" and vals["wind_unit"] == "kmh"
    assert vals["pressure_unit"] == "hPa" and vals["distance_unit"] == "km" and vals["precip_unit"] == "mm"
    assert vals["poll_alerts_seconds"] == 90 and vals["ai_provider"] == "lm_studio"
    assert vals["ai_base_url"] == "http://192.168.1.50:1234/v1" and vals["ai_model"] == "qwen-test"
    assert vals["notify_advisories"] is True and vals["minimize_to_tray"] is True

    # Loading an existing config reflects its values.
    cfg = SimpleNamespace(temperature_unit="C", wind_unit="ms", poll_alerts_seconds=75,
                          ai_enabled=True, ai_provider="ollama", ai_base_url="http://127.0.0.1:11434",
                          ai_model="m1", notify_watch=False, close_to_tray=True)
    d2 = SettingsDialog(cfg)
    assert d2.values()["temperature_unit"] == "C" and d2.values()["wind_unit"] == "ms"
    assert d2.values()["poll_alerts_seconds"] == 75 and d2.values()["ai_enabled"] is True
    assert d2.values()["notify_watch"] is False and d2.values()["close_to_tray"] is True

    # Apply to a live-ish shell: base AppState has no config, so setters/cache are used.
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        window._apply_settings(vals)
        pump(60)
        assert int(window._alert_timer.interval()) == 90_000
        assert int(window._radar_timer.interval()) == 240_000
        assert int(window._forecast_timer.interval()) == 480_000
        assert state.ai_enabled is True and state.ai_model == "qwen-test"
        assert state.ai_provider == "lm_studio"
        assert state.cache.get_setting("ai_model") == "qwen-test"
        assert window.statusBar().currentMessage().startswith("Settings saved")
    finally:
        close_window(window, state)


def test_location_dialog_search_add_and_manage_with_fake_state(qapp):
    now = datetime.now(timezone.utc)
    saved = [
        SavedLocation(id="a", name="Alpha", region="GA", lat=33.0, lon=-84.0, is_home=True, pinned=True),
        SavedLocation(id="b", name="Beta", region="GA", lat=34.0, lon=-85.0, is_home=False, pinned=True),
    ]
    calls = {"search": [], "added": [], "switched": [], "home": [], "pin": [], "removed": [], "order": []}
    found = SavedLocation(id="30132", name="Dallas", region="GA", lat=33.92, lon=-84.84,
                          timezone="America/New_York", zip_code="30132")

    class FakeState:
        def __init__(self):
            self.saved_locations = saved
            self.place = saved[0]
            self.cache = None
            self.config = None
            self.location_configured = True

        def search_places(self, query, callback):
            calls["search"].append(query)
            callback([found], "")

        def add_saved_location(self, loc):
            calls["added"].append(loc)
            if all(x.id != loc.id for x in self.saved_locations):
                self.saved_locations.append(loc)
            return loc

        def switch_location(self, lid):
            calls["switched"].append(lid)
            self.place = next((x for x in self.saved_locations if x.id == lid), self.place)

        def set_home_location(self, lid):
            calls["home"].append(lid)
            for x in self.saved_locations:
                x.is_home = x.id == lid

        def pin_location(self, lid, pinned=True):
            calls["pin"].append((lid, pinned))
            for x in self.saved_locations:
                if x.id == lid:
                    x.pinned = pinned

        def remove_saved_location(self, lid):
            calls["removed"].append(lid)
            self.saved_locations = [x for x in self.saved_locations if x.id != lid]

        def reorder_locations(self, ids):
            calls["order"].append(list(ids))
            by_id = {x.id: x for x in self.saved_locations}
            self.saved_locations = [by_id[i] for i in ids]

    fake = FakeState()
    dialog = LocationDialog(fake)
    dialog.show()
    try:
        assert dialog.saved_list.count() == 2
        assert "HOME" in dialog.saved_list.item(0).text()
        dialog.search_edit.setText("30132")
        dialog.search_btn.click()
        qapp.processEvents()
        assert calls["search"] == ["30132"]
        assert dialog.results_list.count() == 1 and "Dallas" in dialog.results_list.item(0).text()
        assert dialog.add_btn.isEnabled()
        dialog.add_btn.click()
        qapp.processEvents()
        assert calls["added"] == [found] and calls["switched"] == ["30132"]
        assert dialog.saved_list.count() == 3
        assert "Added and switched" in dialog.status_label.text()

        # Select first saved row and exercise Set home / pin / move / delete.
        dialog.saved_list.setCurrentRow(0)
        qapp.processEvents()
        dialog.home_btn.click()
        dialog.pin_btn.click()
        dialog.down_btn.click()
        qapp.processEvents()
        assert calls["home"] == ["a"]
        assert calls["pin"] == [("a", False)]
        assert calls["order"] and calls["order"][-1][0] == "b"
        dialog.saved_list.setCurrentRow(0)
        dialog.delete_btn.click()
        qapp.processEvents()
        assert calls["removed"] and calls["removed"][-1] in {"a", "b"}
        assert dialog.saved_list.count() == 2

        # Empty search is rejected locally, with no network.
        before = len(calls["search"])
        dialog.search_edit.setText("   ")
        dialog.search_btn.click()
        assert len(calls["search"]) == before
        assert "Type a ZIP code" in dialog.status_label.text()
    finally:
        dialog.close()


def test_header_search_button_and_polling_and_mode_pills(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        assert window._tray_allowed() is False  # offscreen / disabled tray never crashes
        assert window.location_combo.count() >= 1
        # Header locations button opens the manage dialog non-modally (no blocking exec).
        dialog = window.open_locations()
        assert isinstance(dialog, LocationDialog) and dialog.isVisible()
        dialog.close()
        # Mode pill is unmistakably LIVE vs REPLAY MODE and never relabels sample as live.
        state.offline = False
        window._on_offline_changed(False)
        state.mode_label = lambda: "LIVE"
        state.snapshotChanged.emit()
        pump(30)
        assert window.mode_pill.text() == "LIVE"
        assert window.mode_pill.property("tone") == "live"
        state.mode_label = lambda: "REPLAY MODE"
        state.snapshotChanged.emit()
        pump(30)
        assert window.mode_pill.text() == "REPLAY MODE"
        assert window.mode_pill.property("tone") == "amber"
        text = window.presentation_label.text()
        assert "MIST" in text and "Open-Meteo" in text and "NOAA NEXRAD" in text
        # Sample place remains clearly marked in presentation provenance even if label changes.
        state.mode_label = lambda: "REPLAY MODE"
        state.presentation_label = window.presentation_label  # no-op; UI derived
        window._update_provenance()
        assert "SAMPLE" in window.presentation_label.text().upper()

        # Polling calls only the matching state method and respects mode/offline/disable switch.
        state.offline = False
        state.app_mode = AppMode.LIVE
        monkeypatch.delenv("MIST_DISABLE_POLLING", raising=False)
        called = {"alerts": 0, "radar": 0, "forecast": 0}
        state.refresh_alerts = lambda: called.__setitem__("alerts", called["alerts"] + 1)
        state.refresh_radar = lambda: called.__setitem__("radar", called["radar"] + 1)
        state.refresh = lambda: called.__setitem__("forecast", called["forecast"] + 1)
        window._poll_alerts()
        window._poll_radar()
        window._poll_forecast()
        assert called == {"alerts": 1, "radar": 1, "forecast": 1}
        # REPLAY mode suppresses automatic polling.
        state.app_mode = AppMode.REPLAY
        window._poll_alerts()
        window._poll_radar()
        window._poll_forecast()
        assert called == {"alerts": 1, "radar": 1, "forecast": 1}
        # Disable env suppresses polling even in LIVE.
        state.app_mode = AppMode.LIVE
        monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
        window._poll_alerts()
        assert called["alerts"] == 1
        # Timer intervals come from config; Save/reload updates them.
        cfg = SimpleNamespace(poll_alerts_seconds=45, poll_radar_seconds=180,
                              poll_forecast_seconds=420, tray_enabled=False)
        state.config = cfg
        window._update_polling_intervals()
        assert window._alert_timer.interval() == 45_000
        assert window._radar_timer.interval() == 180_000
        assert window._forecast_timer.interval() == 420_000
    finally:
        close_window(window, state)


def test_alert_notifications_only_live_fresh_and_deduplicated(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_NOTIFY", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        now = datetime.now(timezone.utc)
        warn = OfficialAlert(
            id="urn:test-warn", event="Tornado Warning", status="Actual", message_type="Alert",
            severity="Extreme", certainty="Observed", urgency="Immediate",
            headline="Tornado Warning for Test County", description="Take cover.", instruction="Take cover now.",
            sender_name="NWS Test", area_desc="Test County", issued=now,
            expires=now + timedelta(minutes=30), source_id="urn:test-warn",
            url="https://api.weather.gov/alerts/urn:test-warn",
        )
        watch = OfficialAlert(
            id="urn:test-watch", event="Severe Thunderstorm Watch", status="Actual", message_type="Alert",
            sender_name="NWS Test", area_desc="Test County", issued=now,
            expires=now + timedelta(hours=2), source_id="urn:test-watch",
        )
        advisory = OfficialAlert(
            id="urn:test-adv", event="Dense Fog Advisory", status="Actual", message_type="Alert",
            sender_name="NWS Test", area_desc="Test County", issued=now,
            expires=now + timedelta(hours=2), source_id="urn:test-adv",
        )
        # Sample/replay state must never raise notifications.
        window._on_alert_notification(warn, "new")
        assert window.last_notification is None

        # Construct a fresh LIVE state (no network; data objects only).
        state.offline = False
        state.app_mode = AppMode.LIVE
        state.place = PLACES[0]
        state.snapshot.location = PLACES[0]
        state.snapshot.mode = "live"
        state.alerts = AlertFeed(
            state="active", alerts=[warn], fetched_at=now, valid_at=now,
            provenance=DataProvenance(
                source_id="nws", source="NWS", product="alerts", coverage="Test", units="text",
                valid_time=now, fetch_time=now, mode="live",
            ),
        )
        window._on_alert_notification(advisory, "new")
        assert window.last_notification is None  # advisories opt-in, off by default
        window._on_alert_notification(warn, "updated")
        assert window.last_notification is None  # updates alone do not notify
        window._on_alert_notification(warn, "new")
        assert window.last_notification is not None
        title, body = window.last_notification
        assert "Tornado Warning" in title and "Test County" in body and "Expires" in body
        # Duplicate signal is deduplicated.
        window.last_notification = None
        window._on_alert_notification(warn, "new")
        assert window.last_notification is None
        # Watch new notifies by default; config can silence warnings.
        state.alerts.alerts.append(watch)
        window._on_alert_notification(watch, "new")
        assert window.last_notification is not None and "Watch" in window.last_notification[0]
        window.last_notification = None
        state.config = SimpleNamespace(notify_warning=True, notify_watch=False, notify_advisories=False)
        state.alerts.alerts.append(OfficialAlert(id="urn:test-watch2", event="Tornado Watch", sender_name="NWS",
                                                area_desc="A", issued=now, expires=now + timedelta(hours=1)))
        window._on_alert_notification(state.alerts.alerts[-1], "new")
        assert window.last_notification is None
        # Stale/cached alerts never notify.
        state.alerts.provenance.mode = "cached"
        state.alerts.alerts.append(OfficialAlert(id="urn:test-warn2", event="Flash Flood Warning",
                                                sender_name="NWS", area_desc="A", issued=now,
                                                expires=now + timedelta(hours=1)))
        window._on_alert_notification(state.alerts.alerts[-1], "new")
        assert window.last_notification is None
    finally:
        close_window(window, state)


def test_cli_parser_supports_daily_driver_flags():
    parser = build_parser()
    args = parser.parse_args(["--demo"])
    assert args.replay is True and args.location is None and args.minimized is False
    args = parser.parse_args(["--replay", "--location", "30132", "--minimized", "--offline"])
    assert args.replay is True and args.location == "30132" and args.minimized is True and args.offline is True
    args = parser.parse_args(["--version"]) if False else parser.parse_args([])
    assert args.replay is False and args.offline is False and args.smoke is False
    # --version exits 0 and prints package version.
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            parser.parse_args(["--version"])
        except SystemExit as exc:
            assert exc.code == 0
    assert "mist-weather" in buf.getvalue()


def test_presentation_hides_new_header_controls_and_settings_tray_guards(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        state.set_workspace("storm")
        state.set_presentation(True)
        pump(80)
        assert window.top_bar.isHidden()
        for widget in (window.locations_btn, window.settings_btn, window.location_combo):
            assert not widget.isVisible()
        assert not window.ai_pane.isVisible() and window.timeline_bar.isVisible()
        assert window.presentation_bar.isVisible()
        assert "SAMPLE" in window.presentation_label.text().upper()
        state.set_presentation(False)
        pump(80)
        assert window.locations_btn.isVisible() and window.settings_btn.isVisible()
        assert window.location_combo.isVisible() and window.refresh_btn.isVisible()
    finally:
        close_window(window, state)


def test_location_dialog_ignores_stale_search_results_and_late_callback(qapp):
    import threading

    callbacks = []

    class FakeState:
        def __init__(self):
            self.saved_locations = []
            self.place = None
            self.config = None
            self.cache = None
            self.location_configured = False

        def search_places(self, query, callback):
            callbacks.append((query, callback))

    first = SavedLocation(id="1", name="First", region="GA", lat=33.0, lon=-84.0)
    second = SavedLocation(id="2", name="Second", region="GA", lat=34.0, lon=-85.0)
    dialog = LocationDialog(FakeState())
    dialog.show()
    try:
        dialog.search_edit.setText("first")
        dialog.search_edit.returnPressed.emit()
        dialog.search_edit.setText("second")
        dialog.search_edit.returnPressed.emit()
        assert len(callbacks) == 2
        assert not dialog.search_btn.isEnabled()
        # The second search finishes first.
        callbacks[1][1]([second], "")
        qapp.processEvents()
        assert dialog.results_list.count() == 1
        assert "Second" in dialog.results_list.item(0).text()
        assert dialog.search_btn.isEnabled()
        # The older request arrives late and must not replace the newer results.
        callbacks[0][1]([first], "")
        qapp.processEvents()
        assert dialog.results_list.count() == 1
        assert "Second" in dialog.results_list.item(0).text()

        # A callback from a worker thread is delivered on the GUI thread.
        seen_threads = []
        original = dialog._set_search_results
        def record(results, error=""):
            seen_threads.append(threading.current_thread() is threading.main_thread())
            original(results, error)
        dialog._set_search_results = record
        dialog.search_btn.click()
        worker = threading.Thread(target=lambda: callbacks[2][1]([first], ""))
        worker.start()
        worker.join(timeout=2)
        assert wait_until(lambda: seen_threads, timeout=2.0)
        assert seen_threads == [True]
        assert "First" in dialog.results_list.item(0).text()

        # Closing invalidates pending searches.
        dialog.search_btn.click()
        dialog.close()
        callbacks[-1][1]([second], "")
        qapp.processEvents()
        assert dialog.results_list.count() == 0
        assert not dialog.search_btn.isEnabled()
    finally:
        dialog.close()


def test_location_dialog_delete_fallback_and_empty_persist(qapp):
    saved = [
        SavedLocation(id="a", name="Alpha", region="GA", lat=33.0, lon=-84.0, is_home=True),
        SavedLocation(id="b", name="Beta", region="GA", lat=34.0, lon=-85.0),
    ]
    cfg = SimpleNamespace(saved_locations=list(saved), home_location_id="a")

    class FakeState:
        def __init__(self):
            self.saved_locations = list(saved)
            self.place = saved[0]
            self.config = cfg
            self.cache = None
            self.location_configured = True

    state = FakeState()
    dialog = LocationDialog(state)
    dialog.show()
    try:
        dialog.saved_list.setCurrentRow(0)
        dialog.delete_btn.click()
        qapp.processEvents()
        assert [x.id for x in state.saved_locations] == ["b"]
        assert dialog.saved_list.count() == 1
        dialog._persist_manage()
        assert [x.id for x in cfg.saved_locations] == ["b"]

        # Deleting the last remaining location persists an empty list, not the old list.
        dialog.saved_list.setCurrentRow(0)
        dialog.delete_btn.click()
        qapp.processEvents()
        assert state.saved_locations == []
        dialog._persist_manage()
        assert cfg.saved_locations == []
    finally:
        dialog.close()


def test_mainwindow_same_place_busy_keeps_ai_conversation(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        window.ai_pane.submit_question("What's the driest two-hour window this afternoon?")
        assert wait_until(lambda: state.last_answer is not None and not window.ai_pane.busy_row.isVisible())
        assert window.ai_pane._answer_cards
        # A routine refresh/poll for the same location keeps the conversation visible.
        window._on_weather_busy(True)
        pump(30)
        assert window.ai_pane._answer_cards
        # Switching to another location clears the old-place conversation.
        state.load_place(PLACES[0])
        pump(40)
        assert window.ai_pane._answer_cards == []
        assert wait_until(lambda: not state.weather_loading)
    finally:
        close_window(window, state)


def test_offline_and_tray_restore_control_polling_timers(qapp, tmp_path, monkeypatch):
    monkeypatch.delenv("MIST_DISABLE_POLLING", raising=False)
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        state.app_mode = AppMode.LIVE
        state.offline = True
        window._on_offline_changed(True)
        assert not window._alert_timer.isActive()
        assert not window._radar_timer.isActive()
        assert not window._forecast_timer.isActive()

        state.offline = False
        window._on_offline_changed(False)
        assert window._alert_timer.isActive()
        assert window._radar_timer.isActive()
        assert window._forecast_timer.isActive()

        # Close-to-tray stops timers; restoring from the tray starts them again.
        window._stop_polling()
        assert not window._alert_timer.isActive()
        window._restore_from_tray()
        assert window._alert_timer.isActive()
        assert window._radar_timer.isActive()
        assert window._forecast_timer.isActive()
    finally:
        close_window(window, state)
    assert not window._alert_timer.isActive()


def test_launch_offline_flag_does_not_persist_to_config(tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id="denver-co")
    try:
        assert state.offline is True
        assert state.config.offline is False
        # A normal launch (no flag) starts online when nothing was saved.
        again = AppState(home=tmp_path, offline=None, place_id="denver-co")
        try:
            assert again.offline is False
        finally:
            again._weather_token += 1
            again._play_timer.stop()
    finally:
        state._weather_token += 1
        state._play_timer.stop()


def test_location_switchers_stay_in_sync_across_tabs(qapp, tmp_path, monkeypatch):
    from mist_weather.providers.places import nearest_radar_sites

    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state = AppState(home=tmp_path, offline=True, place_id="denver-co")
    dallas = SavedLocation("dallas-ga", "Dallas", "GA", 33.9237, -84.8408, "America/New_York")
    dallas.nearest_radars = nearest_radar_sites(dallas.lat, dallas.lon, limit=3)
    state.add_saved_location(dallas)
    window = MainWindow(state)
    window.show()
    try:
        pump(60)
        combos = (
            window.location_combo,
            window.today.place_combo,
            window.radar.location_combo,
            window.storm.location_combo,
        )
        assert all(combo.currentData() == "denver-co" for combo in combos)
        # Change from Radar Room: every tab and the header follow at once.
        idx = window.radar.location_combo.findData("dallas-ga")
        assert idx >= 0
        window.radar.location_combo.setCurrentIndex(idx)
        pump(80)
        assert state.place.id == "dallas-ga"
        assert all(combo.currentData() == "dallas-ga" for combo in combos)
        assert window.radar.map_view._place()[2] == "Dallas, GA"
        site_texts = [window.storm.site_combo.itemText(i) for i in range(window.storm.site_combo.count())]
        assert any("KFFC" in text for text in site_texts)
        # Change from Storm Lab: all other views follow back.
        idx = window.storm.location_combo.findData("denver-co")
        assert idx >= 0
        window.storm.location_combo.setCurrentIndex(idx)
        pump(80)
        assert state.place.id == "denver-co"
        assert all(combo.currentData() == "denver-co" for combo in combos)
        site_texts = [window.storm.site_combo.itemText(i) for i in range(window.storm.site_combo.count())]
        assert any("KFTG" in text for text in site_texts)
    finally:
        close_window(window, state)


def test_cli_home_override_is_applied_before_check(tmp_path, monkeypatch):
    import mist_weather.cli as cli

    monkeypatch.delenv("MIST_HOME", raising=False)
    seen = {}
    monkeypatch.setattr(cli, "_check", lambda: seen.setdefault("home", os.environ.get("MIST_HOME")) and 0 or 0)
    target = str(tmp_path / "mist-data")
    assert cli.main(["--check", "--home", target]) == 0
    assert seen["home"] == target


# ---------------------------------------------------------------------------
# Workstation shell: command header, icon nav, 3-pane layout, telemetry footer
# ---------------------------------------------------------------------------
def test_workstation_shell_command_header_three_pane_and_footer(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        window.resize(1280, 720)
        pump(80)
        assert (window.width(), window.height()) == (1280, 720)
        assert window.top_bar.objectName() == "commandHeader"
        assert window.nav_bar.objectName() == "navBar"
        assert window.workstation_splitter.count() == 3
        assert window.workstation_splitter.widget(0) is window.telemetry_rail_scroll
        assert window.workstation_splitter.widget(1) is window.stack
        assert window.workstation_splitter.widget(2) is window.ai_pane
        sizes = window.workstation_splitter.sizes()
        assert sizes[0] >= 240 and sizes[2] >= 240 and sizes[1] >= 300
        assert window.telemetry_rail_scroll.isVisible() and window.ai_pane.isVisible()
        # Header pills and rich location status line.
        assert window.version_pill.text().startswith("v")
        assert window.mode_pill.text() == "SAMPLE DATA"
        text = window.location_combo.currentText()
        assert "SAMPLE: Cedar Valley" in text and "°N" in text and "°W" in text
        status = window.location_status_label.text()
        assert "SAMPLE" in status or "REPLAY" in status or "OFFLINE" in status
        assert "Updated" in window.updated_label.text()
        # Persistent left rail hosts conditions, alert/SPC, dry window and 48h sparkline.
        rail = window.telemetry_rail
        assert rail is not None and window.telemetry_rail_scroll.widget() is rail
        if isinstance(rail, TelemetryRail):
            assert "°F" in rail.temp_label.text()
            assert rail.dry_headline.text()
            assert rail.sparkline is not None
        else:
            assert hasattr(rail, "body")
        # 24px monospace micro-telemetry footer.
        footer = window.telemetry_footer
        assert footer.objectName() == "telemetryFooter" and footer.height() == 24
        assert "SAMPLE DATA" in window.footer_stream.text()
        assert "KTLX" in window.footer_radar.text() and "SWEEPS" in window.footer_radar.text()
        assert window.footer_cells.text().startswith("CELLS")
        assert window.footer_lightning.text().startswith("LIGHTNING")
        assert "SOFTWARE FALLBACK" in window.footer_renderer.text() or "GL" in window.footer_renderer.text()
        assert "Fcst" in window.freshness_label.text()
        # Collapsing and restoring the AI desk rail keeps a usable center pane.
        window._set_ai_visible(False)
        pump(40)
        assert not window.ai_pane.isVisible()
        window._set_ai_visible(True)
        pump(40)
        assert window.ai_pane.isVisible()
        assert window.workstation_splitter.sizes()[1] >= 300
    finally:
        close_window(window, state)


def test_nav_bar_switches_workspaces_ai_and_replays_tabs(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        nav = window.nav_buttons
        assert list(nav) == ["today", "radar", "storm", "ai", "replays", "settings"]
        assert all(isinstance(b, NavTabButton) and not b.icon().isNull() for b in nav.values())
        nav["radar"].click()
        pump(40)
        assert state.workspace == "radar" and window.stack.currentIndex() == 1
        assert [k for k, b in nav.items() if b.property("active") == "true"] == ["radar"]
        nav["storm"].click()
        pump(40)
        assert state.workspace == "storm" and window.stack.currentIndex() == 2
        assert [k for k, b in nav.items() if b.property("active") == "true"] == ["storm"]
        # AI desk nav reveals the right rail without changing the center workspace.
        window._set_ai_visible(False)
        pump(20)
        assert not window.ai_pane.isVisible()
        nav["ai"].click()
        pump(40)
        assert window.ai_pane.isVisible() and window._active_nav_key == "ai" and state.workspace == "storm"
        assert [k for k, b in nav.items() if b.property("active") == "true"] == ["ai"]
        # Collapsing the AI rail returns the highlight to the active workspace tab.
        window._set_ai_visible(False)
        pump(20)
        assert [k for k, b in nav.items() if b.property("active") == "true"] == ["storm"]
        # Historical replays opens the shared replay timeline on Radar Room.
        nav["replays"].click()
        pump(40)
        assert state.workspace == "radar" and window._active_nav_key == "replays"
        assert window.timeline_bar.isVisible() and "HISTORICAL REPLAY" in window.timeline_title.text().upper()
        assert [k for k, b in nav.items() if b.property("active") == "true"] == ["replays"]
        nav["today"].click()
        pump(40)
        assert state.workspace == "today" and window._active_nav_key == "today"
        assert [k for k, b in nav.items() if b.property("active") == "true"] == ["today"]
        # Presentation hides nav + telemetry rail chrome and restores it afterwards.
        state.set_presentation(True)
        pump(40)
        assert not window.nav_bar.isVisible() and not window.telemetry_rail_scroll.isVisible()
        state.set_presentation(False)
        pump(40)
        assert window.nav_bar.isVisible() and window.telemetry_rail_scroll.isVisible()
    finally:
        close_window(window, state)


def test_telemetry_rail_shows_alert_spc_cell_and_dry_window(qapp):
    from mist_weather.contracts import (
        AlertFeed,
        HourlyPeriod,
        Observation,
        OfficialAlert,
        Place,
        SpcLocationRisk,
        StormCellTrack,
        SupplementalMetrics,
        WeatherSnapshot,
    )
    from zoneinfo import ZoneInfo

    from mist_weather.util import utcnow

    now = utcnow()
    # Pick a fixed-offset local timezone where it is late morning, so the
    # afternoon solver always has untouched windows regardless of the test clock.
    offset_h = 0 if now.hour < 12 else 11 - now.hour
    tz_name = "UTC" if offset_h == 0 else f"Etc/GMT{-offset_h:+d}"
    tz_obj = ZoneInfo(tz_name)
    local_today = now.astimezone(tz_obj).date()
    hourly = []
    for day_off in (0, 1):
        day = local_today + timedelta(days=day_off)
        for h in range(12, 18):
            start = datetime(day.year, day.month, day.day, h, 0, tzinfo=tz_obj).astimezone(timezone.utc)
            hourly.append(HourlyPeriod(
                start=start, end=start + timedelta(hours=1), temperature_f=70.0 + h,
                pop_percent=10.0 if h in (13, 14) else 45.0, wind_speed_mph=8.0,
                short_forecast="Partly cloudy",
            ))
    snap = WeatherSnapshot(
        location=Place("test", "Testville", "CO", 39.7, -105.0, tz_name), timezone=tz_name, mode="live",
        hourly=hourly,
        current=Observation(
            "KDEN", "Denver Station", now, text_description="Light mist", temperature_f=42.0,
            wind_speed_mph=14.0, wind_gust_mph=22.0,
            humidity_percent=84.0, dewpoint_f=38.0, pressure_inhg=29.88, feels_like_f=36.0,
        ),
    )
    alert = OfficialAlert(id="urn:test:412", event="Severe Thunderstorm Warning",
                          issued=now - timedelta(minutes=5), expires=now + timedelta(hours=1))

    class FakeState:
        def __init__(self):
            self.snapshot = snap
            self.supplemental = SupplementalMetrics(us_aqi=38, uv_index=1.2)
            self.alerts = AlertFeed(state="active", alerts=[alert])
            self.offline = False
            self.weather_loading = False
            self.config = None
            self.cache = None
            self.spc_location_risk = SpcLocationRisk(day1_label="ENH", day1_rank=4,
                                                     active_prob_tags=["Tornado 10%", "Wind 30%"])
            self.storm_cells = [StormCellTrack(
                cell_id="KFTG-04", centroid_lat=39.6, centroid_lon=-104.7, peak_dbz=64.0,
                echo_top_km=11.5, speed_mph=28.0, heading_deg=140.0, eta_minutes=22.0,
                closest_approach_nm=9.0,
            )]

        def mode_label(self):
            return "LIVE"

    fake = FakeState()
    rail = TelemetryRail(fake)
    try:
        assert rail.objectName() == "telemetryRail"
        assert rail.rail_mode_pill.text() == "LIVE"
        assert rail.temp_label.text() == "42°F"
        assert "Light mist" in rail.cond_label.text()
        assert "feels like 36" in rail.feels_label.text().lower()
        assert "Gusts 22 mph" in rail.wind_label.text()
        assert rail.humidity_val.text() == "84%"
        assert rail.dew_val.text() == "38°F" and "29.88" in rail.pressure_val.text()
        assert "UV 1 Low" == rail.uv_pill.text()
        assert rail.aqi_pill.text() == "AQI 38 Good"
        assert not rail.spc_pill.isHidden() and "ENH" in rail.spc_pill.text()
        assert rail.alert_card.objectName() == "severeCard"
        assert rail.alert_title.text() == "Severe Thunderstorm Warning"
        assert "#412" in rail.alert_meta.text() and "EXP" in rail.alert_meta.text()
        assert "remaining" in rail.alert_countdown.text()
        assert not rail.cell_pill.isHidden()
        assert "KFTG-04" in rail.cell_pill.text() and "64 dBZ" in rail.cell_pill.text()
        assert "ETA 22m" in rail.cell_pill.text()
        assert "FAVORABLE WINDOW" in rail.dry_headline.text() and "%" in rail.dry_headline.text()
        assert rail.heatbar._hourly and rail.sparkline._temps
        # Clearing alerts, cells and SPC risk returns the rail to calm states.
        fake.alerts = AlertFeed(state="none", alerts=[])
        fake.storm_cells = []
        fake.spc_location_risk = SpcLocationRisk()
        rail.refresh()
        assert rail.alert_card.objectName() == "cardGlass"
        assert rail.alert_title.text() == "No active alerts"
        assert rail.cell_pill.isHidden() and rail.spc_pill.isHidden()
    finally:
        rail.close()


def test_header_location_pill_shows_city_station_and_coordinates(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state = AppState(home=tmp_path, offline=True, place_id="denver-co")
    window = MainWindow(state)
    window.show()
    try:
        pump(80)
        text = window.location_combo.currentText()
        assert "DENVER, CO" in text and "(KFTG)" in text
        assert "°N" in text and "°W" in text
        assert "39.7392" in text and "104.9903" in text
        assert "Updated" in window.updated_label.text()
        assert window.top_bar.objectName() == "commandHeader"
        assert window.telemetry_footer.height() == 24
        assert "OFFLINE" in window.network_label.text()
        state.offline = False
        window._on_offline_changed(False)
        pump(30)
        assert "ONLINE" in window.network_label.text()
    finally:
        close_window(window, state)
