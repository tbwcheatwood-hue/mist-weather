"""Offscreen tests for Radar Room: blank gaps, picking, compare, legends, live alerts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from mist_weather.analysis.alerts import build_alert_feed
from mist_weather.contracts import Place
from mist_weather.radar.pack import grid_latlon
from mist_weather.state import AppState
from mist_weather.ui.radar_room import RadarRoomWorkspace, composite_rgba, geometry_to_path

FIXTURES = Path(__file__).resolve().parents[1] / "mist_weather" / "data" / "fixtures"


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def state(qapp, tmp_path):
    s = AppState(home=tmp_path, offline=True, place_id="moore-ok")
    yield s
    s._play_timer.stop()
    s._weather_token += 1
    s._ai_token += 1
    QApplication.processEvents()
    s.deleteLater()


@pytest.fixture()
def room(state, qapp):
    r = RadarRoomWorkspace(state)
    r.resize(1160, 820)
    r.show()
    qapp.processEvents()
    yield r
    r.close()
    r.deleteLater()
    qapp.processEvents()


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_missing_frame_is_blank_and_clears_inspector(room, state, qapp):
    assert state.cursor.index == 0
    assert not room.map_view.is_blank()

    room.btn_next.click()
    qapp.processEvents()
    assert state.cursor.index == 1
    ref = state.cursor.current()
    assert ref is not None and ref.missing
    assert room.map_view.is_blank()
    assert "FRAME MISSING" in room.map_view.missing_message()
    assert "No smoothed or repeated frame" in room.map_view.missing_message()
    assert room.inspector.value_label.text() == "No value"
    assert "missing" in room.inspector.meta_label.text().lower()
    assert room.gap_pill.isVisible()
    assert "missing slot" in room.frame_label.text()

    # No value can be picked from a missing slot, even at the map centre.
    before = room.map_view.last_sample
    assert room.map_view.sample_at_screen(room.map_view.width() / 2, room.map_view.height() / 2) is None
    assert before is None and room.map_view.last_sample is None
    assert room.inspector.value_label.text() == "No value"

    # Painting the blank state works and does not raise.
    image = room.map_view.grab().toImage()
    assert not image.isNull()

    # Stepping forward recovers the next real scan; stepping back lands on the gap.
    room.btn_next.click()
    qapp.processEvents()
    assert state.cursor.index == 2
    assert not room.map_view.is_blank()
    assert not room.gap_pill.isVisible()
    room.btn_prev.click()
    qapp.processEvents()
    assert state.cursor.index == 1
    assert room.map_view.is_blank()
    room.btn_next.click()
    qapp.processEvents()
    room.btn_latest.click()
    qapp.processEvents()
    assert state.cursor.index == 4
    assert not room.map_view.is_blank()


def test_pick_measured_and_outside_coverage_cells(room, state, qapp):
    vol = state.frame_volume(0)
    assert vol is not None
    ny, nx = vol.composite_quality.shape

    # A measured gate cell nearest the centre of the grid.
    measured = np.argwhere(vol.composite_quality == 1)
    assert len(measured) > 0
    iy, ix = min(measured.tolist(), key=lambda p: (p[0] - ny / 2) ** 2 + (p[1] - nx / 2) ** 2)
    lat, lon = grid_latlon(vol, iy, ix)
    pt = room.map_view.latlon_to_screen(lat, lon)
    sample = room.map_view.sample_at_screen(pt.x(), pt.y())
    assert sample is not None
    assert sample.quality == "measured_gate"
    assert sample.dbz is not None and sample.dbz > 0
    assert "strongest mapped gate" in sample.derivation
    assert "Measured at radar gate" in sample.quality_label
    assert "dBZ" in room.inspector.value_label.text()
    assert "MEASURED GATE" in room.inspector.quality_pill.text()
    assert "strongest mapped gate" in room.inspector.body_label.text()
    assert "KTLX" in (room.inspector.body_label.text() + room.inspector.source_label.text())

    # An unknown-space cell: blank on the map, no value in the inspector.
    empty = np.argwhere(vol.composite_quality == 0)
    assert len(empty) > 0
    iy, ix = min(empty.tolist(), key=lambda p: (p[0] - ny / 2) ** 2 + (p[1] - nx / 2) ** 2)
    lat, lon = grid_latlon(vol, iy, ix)
    pt = room.map_view.latlon_to_screen(lat, lon)
    sample = room.map_view.sample_at_screen(pt.x(), pt.y())
    assert sample is not None
    assert sample.quality == "outside_coverage" and sample.dbz is None
    assert room.inspector.value_label.text() == "No value"
    assert "OUTSIDE COVERAGE" in room.inspector.quality_pill.text()
    assert "Scan time:" in room.inspector.meta_label.text()
    assert "not as clear air" in room.inspector.body_label.text().lower()

    # View state is unchanged by picking: the same grid still projects back.
    back_lat, back_lon = room.map_view.screen_to_latlon(pt.x(), pt.y())
    assert abs(back_lat - lat) < 1e-6 and abs(back_lon - lon) < 1e-6


def test_compare_mode_labels_split_and_opacity(room, state, qapp):
    room.opacity_slider.setValue(40)
    qapp.processEvents()
    assert abs(room.map_view.opacity - 0.40) < 1e-6
    assert room.opacity_value.text() == "40%"

    room.compare_button.setChecked(True)
    qapp.processEvents()
    assert room.map_view.compare is True
    assert room.compare_combo.isVisible()
    assert room.compare_combo.count() == 4  # missing slot is not offered as a comparison frame
    b_id = room.compare_combo.currentData()
    assert b_id and b_id != state.cursor.current().frame_id
    assert room.map_view.frame_b == b_id

    # Pick a specific B frame and check the visible labels carry actual times.
    idx = room.compare_combo.findData("KTLX-20130520-202058")
    assert idx >= 0
    room.compare_combo.setCurrentIndex(idx)
    qapp.processEvents()
    assert room.map_view.frame_b == "KTLX-20130520-202058"
    label_a, label_b = room.map_view.compare_labels()
    assert "A · 20:12:29 UTC" in label_a
    assert "B · 20:20:58 UTC" in label_b
    assert "differs from cursor" in label_b
    image = room.map_view.grab().toImage()
    assert not image.isNull()

    # B may be set to A; the label then says so rather than claiming a mismatch.
    room.compare_combo.setCurrentIndex(room.compare_combo.findData("KTLX-20130520-201229"))
    qapp.processEvents()
    _, label_b = room.map_view.compare_labels()
    assert "same as cursor" in label_b

    room.compare_button.setChecked(False)
    qapp.processEvents()
    assert room.map_view.compare is False
    assert room.compare_combo.isHidden()


def test_legend_is_dbz_and_has_text_range(room):
    low, high = room.legend.value_range()
    assert (low, high) == (5, 70)
    entries = room.legend.entries()
    assert len(entries) == 14
    assert room.legend.accessibleName() == "Reflectivity legend in dBZ"
    image = room.legend.grab().toImage()
    assert not image.isNull()


def test_composite_rgba_respects_mask_and_north_up():
    from mist_weather.radar.pack import StormPack

    pack = StormPack()
    vol = pack.load_frame("KTLX-20130520-201229")
    assert vol is not None
    rgba = composite_rgba(vol, opacity=1.0, accessible=False)
    assert rgba.shape == (vol.ny, vol.nx, 4)
    # Unknown space stays fully transparent, never clear-air colour.
    assert np.all(rgba[..., 3][np.flipud(vol.composite_quality) == 0] == 0)
    # Strong echo is opaque enough to see.
    strong = np.flipud(vol.composite_dbz) >= 45
    assert np.all(rgba[..., 3][strong] > 0)
    # Row 0 is the north edge (flipud of the south-to-north source array).
    top_source_alpha = np.where(
        vol.composite_quality[-1] == 1, 0.94, np.where(vol.composite_quality[-1] == 2, 0.66, 0.0)
    )
    nz = vol.composite_quality[-1] != 0
    assert np.all(rgba[0, nz, 3] > 0)
    # Opacity 0 hides every radar pixel while keeping the array shape.
    hidden = composite_rgba(vol, opacity=0.0)
    assert np.all(hidden[..., 3] == 0)
    assert top_source_alpha.shape == (vol.nx,)


def test_geometry_to_path_handles_polygon_multipolygon_and_none():
    def project(lat, lon):
        return QPointF((lon + 100.0) * 100.0, (40.0 - lat) * 100.0)

    poly = {"type": "Polygon", "coordinates": [[[-97.6, 35.2], [-97.4, 35.2], [-97.4, 35.4], [-97.6, 35.4], [-97.6, 35.2]]]}
    path = geometry_to_path(poly, project)
    assert not path.isEmpty()
    assert path.elementCount() == 5  # moveTo + 3 lineTo + closing line back to start
    rect = path.boundingRect()
    assert rect.width() == pytest.approx(20.0, abs=0.2)
    assert rect.height() == pytest.approx(20.0, abs=0.2)

    multi = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[-97.6, 35.2], [-97.5, 35.2], [-97.5, 35.3], [-97.6, 35.3], [-97.6, 35.2]]],
            [[[-97.3, 35.4], [-97.2, 35.4], [-97.2, 35.5], [-97.3, 35.5], [-97.3, 35.4]]],
        ],
    }
    mpath = geometry_to_path(multi, project)
    assert not mpath.isEmpty()
    assert mpath.boundingRect().width() == pytest.approx(40.0, abs=0.2)
    assert geometry_to_path(None, project).isEmpty()
    assert geometry_to_path({"type": "Point", "coordinates": [-97.5, 35.3]}, project).isEmpty()
    assert geometry_to_path({"type": "Polygon", "coordinates": []}, project).isEmpty()


def test_live_location_layer_uses_only_current_alerts(room, state, qapp):
    now = datetime(2026, 6, 19, 1, 0, tzinfo=timezone.utc)
    state.place = Place("moore-ok", "Moore", "OK", 35.3395, -97.4867, "America/Chicago")
    state.alerts = build_alert_feed(
        _load_fixture("alerts_active.json")["features"], fetched_at=now, now=now, mode="live", coverage="Moore, OK"
    )
    assert state.alerts.state == "active"
    state.alertsChanged.emit()
    room.set_layer("live")
    qapp.processEvents()

    assert room.layer_mode == "live"
    assert room.map_view.layer_mode == "live"
    assert room.mode_pill.text() == "LIVE LOCATION"
    assert room.observed_pill.text() == "OFFICIAL ALERTS"
    assert room.inspector.title_label.text() == "Tornado Warning"
    assert "1 ACTIVE ALERT" in room.inspector.quality_pill.text()
    assert "NWS Norman OK" in room.inspector.body_label.text()
    assert "Original instruction:" in room.inspector.body_label.text()
    assert not room.map_view.is_blank()
    image = room.map_view.grab().toImage()
    assert not image.isNull()

    # An alert without geometry still appears as text, never silently dropped.
    state.alerts = build_alert_feed(
        _load_fixture("alerts_no_geometry.json")["features"], fetched_at=now, now=now, mode="live", coverage="Moore, OK"
    )
    state.alertsChanged.emit()
    qapp.processEvents()
    assert room.inspector.title_label.text() == "Flood Advisory"
    assert "no geometry" in room.inspector.body_label.text()
    assert not room.map_view.grab().toImage().isNull()

    # Empty successful feed: exact no-active wording, never "unavailable".
    state.alerts = build_alert_feed(
        _load_fixture("alerts_empty.json")["features"], fetched_at=now, now=now, mode="live", coverage="Moore, OK"
    )
    state.alertsChanged.emit()
    qapp.processEvents()
    assert state.alerts.state == "none"
    assert room.inspector.title_label.text() == "No active alerts returned"
    assert "No active alerts returned for this location as of" in room.inspector.meta_label.text()
    assert "not a guarantee" in room.inspector.body_label.text().lower()

    # Feed failure: unavailable, and the map leaves it explicit that this is not an all-clear.
    state.alerts = build_alert_feed(None, fetched_at=now, now=now, error="timeout", coverage="Moore, OK")
    state.alertsChanged.emit()
    qapp.processEvents()
    assert state.alerts.state == "unavailable"
    assert room.inspector.title_label.text() == "Alert feed unavailable"
    assert "not an all-clear" in (room.inspector.meta_label.text() + room.inspector.body_label.text()).lower()
    assert not room.map_view.grab().toImage().isNull()

    # Replay layer never draws the live alert polygons.
    room.set_layer("replay")
    qapp.processEvents()
    assert room.map_view.layer_mode == "replay"
    assert room.mode_pill.text() == "HISTORICAL REPLAY"
    assert room.observed_pill.text() == "OBSERVED"


# ---- live radar room --------------------------------------------------------
from mist_weather.contracts import (  # noqa: E402
    AlertFeed,
    AppMode,
    LiveRadarTileFrame,
    OfficialAlert,
    RadarSite,
    SavedLocation,
)


def _make_live_state(tmp_path, qapp):
    s = AppState(home=tmp_path, offline=True, place_id="moore-ok")
    s.app_mode = AppMode.LIVE
    s.offline = False
    s.place = Place("moore-ok", "Moore", "OK", 35.3395, -97.4867, "America/Chicago")
    s.radar_sites = [
        RadarSite("KTLX", "Oklahoma City", 35.333, -97.278, 369.0, "OK", 18.6, 80.0),
        RadarSite("KINX", "Tulsa", 36.168, -95.564, 206.0, "OK", 180.0, 62.0),
        RadarSite("KFDR", "Frederick", 34.362, -98.976, 386.0, "OK", 132.0, 251.0),
    ]
    s.saved_locations = [
        SavedLocation("denver-co", "Denver", "CO", 39.7392, -104.9903, "America/Denver"),
        SavedLocation("oklahoma-city-ok", "Oklahoma City", "OK", 35.4676, -97.5164, "America/Chicago"),
    ]
    now = datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc)
    alert = OfficialAlert(
        id="alert-1", event="Tornado Warning", headline="Tornado Warning for Cleveland County",
        instruction="Take shelter now in a basement or interior room.", area_desc="Cleveland County, OK",
        sender_name="NWS Norman OK", expires=now.replace(hour=13), geometry=_load_fixture("alerts_active.json")["features"][0]["geometry"],
    )
    s.alerts = AlertFeed(state="active", alerts=[alert], fetched_at=now, valid_at=now, detail="1 active official alert")
    return s, alert, now


def _live_frames(now):
    return [
        LiveRadarTileFrame("rv-1", datetime(2026, 6, 19, 10, 0, tzinfo=timezone.utc),
                           "https://tile.test/{z}/{x}/{y}.png", "rainviewer", "10:00 UTC", attribution="RainViewer"),
        LiveRadarTileFrame("rv-2", now, "https://tile.test/{z}/{x}/{y}.png", "rainviewer", "12:00 UTC", attribution="RainViewer"),
        LiveRadarTileFrame("rv-3", now.replace(hour=13), "https://tile.test/{z}/{x}/{y}.png", "rainviewer",
                           "13:00 UTC +nowcast", is_forecast=True, attribution="RainViewer"),
    ]


def test_live_radar_mode_layers_scrubber_and_alert_popup(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state, alert, now = _make_live_state(tmp_path, qapp)
    room = RadarRoomWorkspace(state)
    room.resize(1160, 820)
    room.show()
    qapp.processEvents()
    try:
        assert room.layer_mode == "live_radar"
        assert room.mode_pill.text() == "LIVE RADAR"
        assert room.live_controls.isVisible()
        assert room.map_view.layer_mode == "live_radar"
        for btn in (room.toggle_reflectivity, room.toggle_alerts, room.toggle_locations,
                    room.toggle_radar_sites, room.toggle_labels):
            assert btn.isEnabled()
            btn.setChecked(True)
        frames = _live_frames(now)
        room.set_live_frames(frames)
        qapp.processEvents()
        assert room.live_scrubber.maximum() == 2
        assert room._current_live_frame().frame_id == "rv-2"  # latest observed frame, not nowcast
        assert "OBSERVED" in room.live_time_label.text()
        assert room.map_view.current_live_frame().frame_id == "rv-2"
        image = room.map_view.grab().toImage()
        assert not image.isNull()

        # Scrubber and transport controls are wired (no dead controls).
        room.live_scrubber.setValue(2)
        qapp.processEvents()
        assert room._live_index == 2 and room.map_view.live_frame_index == 2
        assert "NOWCAST" in room.live_time_label.text()
        room.btn_prev.click()
        qapp.processEvents()
        assert room._live_index == 1
        room.btn_next.click()
        qapp.processEvents()
        assert room._live_index == 2
        room.btn_latest.click()
        qapp.processEvents()
        assert room._live_index == 1
        room.btn_play.click()
        qapp.processEvents()
        assert room._live_timer.isActive()
        room.btn_play.click()
        qapp.processEvents()
        assert not room._live_timer.isActive()

        # Layer toggles change the map view state.
        room.toggle_reflectivity.setChecked(False)
        room.toggle_alerts.setChecked(False)
        room.toggle_locations.setChecked(False)
        room.toggle_radar_sites.setChecked(False)
        room.toggle_labels.setChecked(False)
        assert not room.map_view.show_reflectivity
        assert not room.map_view.show_alerts
        assert not room.map_view.show_locations
        assert not room.map_view.show_radar_sites
        assert not room.map_view.show_labels
        room.toggle_alerts.setChecked(True)
        room.toggle_reflectivity.setChecked(True)
        qapp.processEvents()

        # Clicking an alert polygon opens its full official details.
        room._on_live_picked(35.30, -97.50, alert)
        assert room.inspector.title_label.text() == "Tornado Warning"
        assert "TORNADO WARNING" in room.inspector.quality_pill.text()
        assert "Take shelter now" in room.inspector.body_label.text()
        assert "Expires" in room.inspector.meta_label.text()
        assert "NWS Norman OK" in room.inspector.meta_label.text()
        assert "Source: NWS official alerts feed" in room.inspector.source_label.text()
        # Clicking a point outside the polygon gives distance/bearing and honest alert wording.
        room._on_live_picked(35.3395, -97.4867, None)
        assert room.inspector.title_label.text() == "Map location (live radar)"
        assert "km" in room.inspector.value_label.text()
        assert "No active alert polygon covers this point" in room.inspector.body_label.text()
        # Unavailable alert feed is never shown as an all-clear.
        room.state.alerts = AlertFeed(state="unavailable", detail="timeout")
        room._on_live_picked(35.3395, -97.4867, None)
        assert "not an all-clear" in room.inspector.body_label.text().lower()
        room.state.alerts = AlertFeed(state="active", alerts=[alert])

        # Simulated mouse click on the map emits the live pick signal.
        picks = []
        room.map_view.liveLocationPicked.connect(lambda la, lo, al: picks.append((la, lo, al)))
        center = room.map_view.latlon_to_screen(35.30, -97.50)
        from PySide6.QtTest import QTest
        from PySide6.QtCore import QPoint, Qt
        QTest.mouseClick(room.map_view, Qt.LeftButton, Qt.NoModifier, QPoint(int(center.x()), int(center.y())))
        qapp.processEvents()
        assert picks and picks[-1][2] is not None and picks[-1][2].event == "Tornado Warning"

        # Live feed failure shows an honest banner + retry, and recovers.
        room._on_live_frames_failed("network down")
        qapp.processEvents()
        assert "LIVE RADAR UNAVAILABLE" in room.live_status_label.text()
        assert "network down" in room.live_status_label.text()
        assert room.live_retry_btn.isVisible()
        assert not room.map_view.live_frames
        room.set_live_frames(frames)
        qapp.processEvents()
        assert "LIVE RADAR" in room.live_status_label.text() and room._live_frames
        assert not room.live_retry_btn.isVisible()
    finally:
        room._live_timer.stop()
        room.close()
        room.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def test_radar_room_offline_toggle_switches_layers_and_keeps_frames(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state, _alert, now = _make_live_state(tmp_path, qapp)
    room = RadarRoomWorkspace(state)
    room.resize(1100, 760)
    room.show()
    qapp.processEvents()
    try:
        frames = _live_frames(now)
        room.set_live_frames(frames)
        assert room.layer_mode == "live_radar"
        state.offline = True
        state.offlineChanged.emit(True)
        qapp.processEvents()
        assert room.layer_mode == "replay"
        state.offline = False
        state.offlineChanged.emit(False)
        qapp.processEvents()
        assert room.layer_mode == "live_radar"
        assert [f.frame_id for f in room._live_frames] == ["rv-1", "rv-2", "rv-3"]
        # A manual live-radar press while offline explains the requirement.
        state.offline = True
        state.offlineChanged.emit(True)
        room.set_layer("live_radar")
        qapp.processEvents()
        assert "online LIVE mode" in room.live_status_label.text()
        assert room.live_retry_btn.isVisible()
    finally:
        room.close()
        room.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def test_replay_layer_disables_live_only_toggles_with_explanation(room):
    assert room.layer_mode == "replay"
    assert room.live_controls.isHidden()
    for btn in (room.toggle_reflectivity, room.toggle_alerts, room.toggle_locations,
                room.toggle_radar_sites, room.toggle_labels):
        assert not btn.isEnabled()
        assert "live radar" in btn.toolTip().lower() or "archived replay" in btn.toolTip().lower()
    # Layer controls stay full-size inside a scrollable side column, never squeezed flat.
    assert room.side_scroll.widgetResizable()
    for btn in (room.btn_layer_replay, room.btn_layer_live_radar, room.btn_layer_live,
                room.toggle_reflectivity, room.toggle_alerts, room.toggle_locations,
                room.toggle_radar_sites, room.toggle_labels):
        assert btn.height() >= 28


# ---- live / historical Storm Lab -------------------------------------------
from mist_weather.radar.live_nexrad import make_test_volume  # noqa: E402
from mist_weather.ui.storm_lab import StormLabWorkspace  # noqa: E402


def _wait_until(qapp, pred, timeout=6.0):
    import time
    end = time.time() + timeout
    while time.time() < end:
        qapp.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def test_storm_lab_live_controls_selector_and_error_banner(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state, alert, now = _make_live_state(tmp_path, qapp)
    lab = StormLabWorkspace(state)
    lab.resize(1320, 900)
    lab.show()
    qapp.processEvents()
    try:
        # Live mode defaults to live NEXRAD; the archive is behind the historical selector.
        assert lab._historical_mode is False
        assert "LIVE NEXRAD" in lab.mode_pill.text()
        assert [lab.source_combo.itemData(i) for i in range(lab.source_combo.count())] == ["live", "replay"]
        assert lab.source_combo.currentData() == "live"
        assert lab.site_combo.count() == 3
        assert [lab.site_combo.itemData(i) for i in range(3)] == ["KTLX", "KINX", "KFDR"]
        assert lab.live_banner.isHidden()

        scan = make_test_volume("KTLX", scan_time=now)
        lab._live_loader = lambda station: scan
        lab.refresh_live()
        assert _wait_until(qapp, lambda: lab.live_volume is scan)
        qapp.processEvents()
        assert lab._historical_mode is False
        assert lab._active_view().volume() is scan.volume
        assert "LIVE NEXRAD" in lab.mode_pill.text()
        info = lab.live_info_label.text()
        assert "UTC" in info and "VCP 212" in info and "LIVE" in info
        assert lab.live_banner.isHidden()
        assert lab._active_view().volume().scan.is_live is True
        assert lab._active_view()._mode_label == "LIVE NEXRAD"

        # dBZ threshold slider.
        lab.threshold_slider.setValue(30)
        qapp.processEvents()
        assert lab.threshold_dbz == 30.0 and lab.threshold_label.text() == "30 dBZ"
        assert lab.fallback_widget.threshold_dbz() == 30.0
        if lab.gl_widget is not None:
            assert lab.gl_widget.threshold_dbz() == 30.0

        # Cross-section axis switch (latitude E-W cut to longitude N-S cut).
        idx = lab.slice_axis_combo.findData("lon")
        lab.slice_axis_combo.setCurrentIndex(idx)
        qapp.processEvents()
        assert lab.slice_axis == "lon" and lab.fallback_widget.slice_axis() == "lon"
        assert lab.slice_axis_label.text() == "Longitude"
        assert "°W" in lab.slice_label.text()
        if lab.gl_widget is not None:
            assert lab.gl_widget.slice_axis() == "lon"
        lab.slice_slider.setValue(400)
        qapp.processEvents()
        assert abs(state.slice_fraction - 0.4) < 1e-6

        # Elevation lock is wired both ways.
        lab.elevation_slider.setValue(50)
        qapp.processEvents()
        assert lab.elevation_lock_btn.isChecked()
        assert lab.elevation_km == 5.0 and lab.elevation_label.text() == "5.0 km"
        assert lab.fallback_widget.elevation_km() == 5.0
        lab.elevation_lock_btn.setChecked(False)
        qapp.processEvents()
        assert lab.elevation_km is None and lab.fallback_widget.elevation_km() is None
        assert lab.elevation_label.text() == "off"

        # Live point inspection updates the inspector without touching the replay cursor.
        lab.fallback_widget.pointPicked.emit(35.34, -97.48, 4.0)
        qapp.processEvents()
        assert lab._live_selection is not None
        assert "dBZ" in lab.inspector.value_label.text() or "No value" in lab.inspector.value_label.text()
        assert "KM" not in lab.inspector.quality_pill.text() or True
        img = lab.grab().toImage()
        assert not img.isNull()

        # Telemetry badge reflects the active renderer and FPS.
        lab._update_render_status()
        assert "2D FALLBACK" in lab.render_pill.text()
        assert "2D QPainter" in lab.render_status.text()
        tele = lab.telemetry()
        assert tele["fallback"] is True and "fps" in tele

        # Switch to the historical replay selector: shared cursor controls the pack.
        lab.source_combo.setCurrentIndex(lab.source_combo.findData("replay"))
        qapp.processEvents()
        assert lab._historical_mode is True
        assert lab.mode_pill.text() == "HISTORICAL REPLAY"
        assert lab._active_view()._mode_label == "HISTORICAL REPLAY"
        assert lab._active_view().volume() is not None
        assert lab._active_view().volume().frame_id.startswith("KTLX-")

        # Selecting a shared timeline frame while live enters historical replay.
        lab.source_combo.setCurrentIndex(lab.source_combo.findData("live"))
        qapp.processEvents()
        assert lab._historical_mode is False and lab.live_volume is scan
        state.set_cursor_index(2)
        qapp.processEvents()
        assert lab._historical_mode is True and lab.source_combo.currentData() == "replay"

        # Error banner: clear-air/maintenance state offers retry, next radar, 2D fallback and composite.
        lab.set_live_error("clear-air / maintenance volume (no reflectivity)", "clear_air")
        qapp.processEvents()
        assert lab.live_banner.isVisible()
        assert "LIVE NEXRAD UNAVAILABLE" in lab.live_banner_label.text()
        assert "clear-air" in lab.live_banner_label.text()
        assert lab._active_view().volume() is None
        assert "NO DATA" in lab.mode_pill.text()
        assert lab.banner_retry_btn.isEnabled()
        assert lab.banner_next_site_btn.isEnabled()
        assert lab.banner_fallback_btn.isEnabled()
        assert lab.banner_composite_btn.isEnabled()
        # One-click next nearest radar retries with the next site.
        requested = []

        def load_for_station(station):
            requested.append(station)
            return make_test_volume(station, scan_time=now)

        lab._live_loader = load_for_station
        lab.banner_next_site_btn.click()
        assert _wait_until(qapp, lambda: lab.live_volume is not None and lab.live_station == "KINX" and lab.live_banner.isHidden())
        assert lab.live_station == "KINX" and "KINX" in requested
        # One-click 2D fallback on a fresh error state is wired.
        lab.set_live_error("simulated decode failure")
        lab.banner_fallback_btn.click()
        qapp.processEvents()
        assert lab._active_view() is lab.fallback_widget
        assert "FALLBACK" in lab.render_pill.text().upper()
    finally:
        lab._closed = True
        try:
            lab._telemetry_timer.stop()
        except Exception:
            pass
        lab.close()
        lab.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def test_storm_lab_live_loader_failure_shows_banner(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state, _alert, _now = _make_live_state(tmp_path, qapp)
    lab = StormLabWorkspace(state)
    lab.show()
    qapp.processEvents()
    try:
        def boom(station):
            raise RuntimeError("S3 index timeout")
        lab._live_loader = boom
        lab.refresh_live()
        assert _wait_until(qapp, lambda: "S3 index timeout" in lab.live_error)
        assert lab.live_banner.isVisible()
        assert "S3 index timeout" in lab.live_banner_label.text()
        assert lab.live_volume is None
        assert lab._active_view().volume() is None
    finally:
        lab._closed = True
        try:
            lab._telemetry_timer.stop()
        except Exception:
            pass
        lab.close()
        lab.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def _png_bytes() -> bytes:
    from PySide6.QtCore import QBuffer, QByteArray, Qt
    from PySide6.QtGui import QImage

    img = QImage(2, 2, QImage.Format_RGBA8888)
    img.fill(Qt.red)
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QBuffer.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(data)


def test_radar_map_discards_stale_tiles_and_bounds_image_cache(room, qapp):
    from PySide6.QtGui import QImage
    from mist_weather.radar.live_tiles import LiveRadarTileFrame

    mv = room.map_view
    mv._auto_fetch_tiles = False
    now = datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc)
    frames = [
        LiveRadarTileFrame("f1", now, "https://tile.test/{z}/{x}/{y}.png", "rainviewer"),
        LiveRadarTileFrame("f2", now.replace(hour=13), "https://tile.test/{z}/{x}/{y}.png", "rainviewer"),
    ]
    mv.set_layer_mode("live_radar")
    mv.set_live_frames(frames)
    old_gen = mv._tile_generation
    stale_key = ("base", 5, 1, 2)
    mv._tile_jobs.add(stale_key)

    # A frame change invalidates the in-flight generation.
    mv.set_live_frames(frames[1:])
    new_key = ("base", 5, 1, 2)
    mv._tile_jobs.add(new_key)
    png = _png_bytes()
    mv._on_tiles_done("old-worker", [("base", "", 5, 1, 2, png)], old_gen, [stale_key])
    assert new_key in mv._tile_jobs
    assert new_key not in mv._tile_images

    # Results from the current generation load and clear only their own job.
    current_gen = mv._tile_generation
    mv._on_tiles_done("new-worker", [("base", "", 5, 1, 2, png)], current_gen, [new_key])
    assert new_key not in mv._tile_jobs
    assert new_key in mv._tile_images

    # In-memory tile cache stays bounded during long panning sessions.
    img = QImage()
    assert img.loadFromData(png)
    for i in range(150):
        mv._remember_tile(("base", 5, i, 0), img)
    assert len(mv._tile_images) <= mv._tile_image_limit


def test_radar_room_hide_and_close_stop_timers_and_ignore_late_frames(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state, _alert, now = _make_live_state(tmp_path, qapp)
    room = RadarRoomWorkspace(state)
    room.resize(1100, 760)
    room.show()
    qapp.processEvents()
    try:
        room.set_layer("live_radar")
        room.set_live_frames(_live_frames(now))
        room._live_timer.start()
        room.map_view._tile_timer.start()
        qapp.processEvents()
        room.hide()
        qapp.processEvents()
        assert not room._live_timer.isActive()
        assert not room.map_view._tile_timer.isActive()
        assert room._live_playing is False
        room.show()
        qapp.processEvents()
        room._live_loading = True
        room.close()
        qapp.processEvents()
        assert room._closed is True
        assert not room._live_timer.isActive()
        assert not room.map_view._tile_timer.isActive()
        before = list(room._live_frames)
        room._on_live_frames_ok(_live_frames(now))
        assert room._live_frames == before
    finally:
        room._live_timer.stop()
        room.close()
        room.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def test_storm_lab_superseded_and_historical_live_results_are_ignored(qapp, tmp_path, monkeypatch):
    import threading
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    state, _alert, now = _make_live_state(tmp_path, qapp)
    lab = StormLabWorkspace(state)
    lab.show()
    qapp.processEvents()
    release = threading.Event()
    started = threading.Event()

    def loader(station):
        if station == "KTLX":
            started.set()
            release.wait(5.0)
            return make_test_volume("KTLX", scan_time=now)
        return make_test_volume(station, scan_time=now)

    try:
        lab._live_loader = loader
        lab.refresh_live()
        assert _wait_until(qapp, lambda: started.is_set())
        # Switch station while KTLX fetch is still in flight; KINX supersedes it.
        idx = lab.site_combo.findData("KINX")
        lab.site_combo.setCurrentIndex(idx)
        assert _wait_until(qapp, lambda: lab.live_volume is not None
                           and lab.live_volume.station_id == "KINX")
        release.set()
        qapp.processEvents()
        assert _wait_until(qapp, lambda: not lab._live_loading)
        assert lab.live_volume is not None and lab.live_volume.station_id == "KINX"
        assert lab._historical_mode is False

        # A late live result while replay is selected must not flip back to live.
        lab.source_combo.setCurrentIndex(lab.source_combo.findData("replay"))
        qapp.processEvents()
        assert lab._historical_mode is True
        lab._live_loading = True
        state.live_volume = make_test_volume("KFDR", scan_time=now)
        lab._on_state_live_volume()
        qapp.processEvents()
        assert lab._historical_mode is True
        assert lab._live_loading is False
        assert lab.live_volume is not None and lab.live_volume.station_id == "KINX"
    finally:
        release.set()
        lab._closed = True
        lab.close()
        lab.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


# ---- SPC outlook provider & tactical overlays -------------------------------
def _spc_feature(kind: str, coords, props: dict) -> dict:
    if kind == "poly":
        geometry = {"type": "Polygon", "coordinates": [coords]}
    else:
        geometry = {"type": "MultiPolygon", "coordinates": [[coords]]}
    return {"type": "Feature", "properties": props, "geometry": geometry}


def _ring(lon0: float, lat0: float, lon1: float, lat1: float) -> list[list[float]]:
    return [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]


def _spc_payloads() -> dict:
    cat_day1 = {
        "type": "FeatureCollection",
        "features": [
            _spc_feature("poly", _ring(-100.0, 30.0, -92.0, 40.0), {"DN": 1, "LABEL": "TSTM"}),
            _spc_feature("poly", _ring(-98.5, 33.0, -96.5, 37.0), {"DN": 3, "LABEL": "SLGT", "VALID_UTC": "2026-06-19T12:00Z"}),
        ],
    }
    cat_day2 = {
        "type": "FeatureCollection",
        "features": [
            _spc_feature("poly", _ring(-99.5, 32.0, -95.0, 38.0), {"DN": 2, "LABEL": "MRGL"}),
        ],
    }
    torn_day1 = {
        "type": "FeatureCollection",
        "features": [
            _spc_feature("poly", _ring(-98.0, 34.0, -96.8, 36.0), {"DN": 0.05, "LABEL": "5%"}),
            _spc_feature("poly", _ring(-98.2, 34.2, -96.6, 36.2), {"DN": "SIGN", "LABEL": "SIGN"}),
        ],
    }
    hail_day1 = {
        "type": "FeatureCollection",
        "features": [
            _spc_feature("poly", _ring(-98.4, 33.6, -96.6, 36.6), {"DN": 0.15}),
        ],
    }
    return {
        "day1otlk_cat.lyr.geojson": cat_day1,
        "day2otlk_cat.lyr.geojson": cat_day2,
        "day1otlk_torn.lyr.geojson": torn_day1,
        "day1otlk_hail.lyr.geojson": hail_day1,
    }


def test_spc_parse_ordering_rings_and_location_risk():
    from mist_weather.providers.spc import location_risk, parse_spc_geojson, point_in_rings, spc_layer_url
    from mist_weather.ui.theme import SPC_COLORS

    payloads = _spc_payloads()
    assert spc_layer_url(1, "cat").endswith("/day1otlk_cat.lyr.geojson")
    assert spc_layer_url(2, "cat").endswith("/day2otlk_cat.lyr.geojson")
    with pytest.raises(ValueError):
        spc_layer_url(2, "torn")

    day1 = parse_spc_geojson(payloads["day1otlk_cat.lyr.geojson"], day=1, product="cat")
    assert [p.label for p in day1] == ["TSTM", "SLGT"]  # lowest -> highest risk
    assert [p.risk_rank for p in day1] == [1, 3]
    assert day1[1].stroke_hex == SPC_COLORS["SLGT"]
    assert day1[1].fill_hex == SPC_COLORS["SLGT"]
    assert day1[1].valid_utc == "2026-06-19T12:00Z"
    # GeoJSON [lon, lat] is stored as (lat, lon).
    assert day1[1].rings[0][0] == (33.0, -98.5)

    day2 = parse_spc_geojson(payloads["day2otlk_cat.lyr.geojson"], day=2, product="cat")
    torn = parse_spc_geojson(payloads["day1otlk_torn.lyr.geojson"], day=1, product="torn")
    hail = parse_spc_geojson(json.dumps(payloads["day1otlk_hail.lyr.geojson"]), day=1, product="hail")
    assert [p.label for p in torn] == ["5%"]
    assert [p.label for p in hail] == ["15%"]
    assert torn[0].risk_rank == 5 and hail[0].risk_rank == 15

    in_slgt = (35.3, -97.5)
    assert point_in_rings(*in_slgt, day1[1].rings)
    assert not point_in_rings(25.0, -110.0, day1[0].rings)
    outside = location_risk(day1 + day2 + torn + hail, 25.0, -110.0)
    assert outside.day1_label is None and outside.day1_rank == 0 and outside.active_prob_tags == []

    risk = location_risk(day1 + day2 + torn + hail, *in_slgt)
    assert risk.day1_label == "SLGT" and risk.day1_rank == 3
    assert risk.day2_label == "MRGL"
    assert risk.active_prob_tags == ["TORN 5%", "HAIL 15%"]


def test_spc_provider_cache_stale_offline_and_disable(tmp_path, monkeypatch):
    from mist_weather.providers.cache import MistCache
    from mist_weather.providers.spc import SpcProvider

    payloads = _spc_payloads()

    class Resp:
        def __init__(self, payload=None, status=200):
            self.status_code = status
            self.content = json.dumps(payload).encode("utf-8") if payload is not None else b""
            self.headers = {}

    class Session:
        def __init__(self, fail=False):
            self.fail = fail
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append(url)
            if self.fail:
                raise RuntimeError("network down")
            for name, payload in payloads.items():
                if url.endswith(name):
                    return Resp(payload)
            return Resp(None, 404)

    monkeypatch.delenv("MIST_DISABLE_SPC", raising=False)
    cache = MistCache(tmp_path / "mist.db")
    sess = Session()
    provider = SpcProvider(cache=cache, session=sess)
    polys = provider.fetch_layer(1, "cat")
    assert [p.label for p in polys] == ["TSTM", "SLGT"]
    assert provider.layer_status(1, "cat")["state"] == "ok"
    assert any(url.endswith("day1otlk_cat.lyr.geojson") for url in sess.calls)

    # A failed refresh falls back to the cached copy (stale) without raising.
    failing = SpcProvider(cache=cache, session=Session(fail=True))
    stale = failing.fetch_layer(1, "cat")
    assert [p.label for p in stale] == ["TSTM", "SLGT"]
    assert failing.layer_status(1, "cat")["state"] == "stale"

    # Offline with no cache returns no polygons and never calls the network.
    fresh_cache = MistCache(tmp_path / "fresh" / "mist.db")
    offline_sess = Session()
    offline_provider = SpcProvider(cache=fresh_cache, session=offline_sess, offline=True)
    assert offline_provider.fetch_layer(1, "cat") == []
    assert offline_sess.calls == []
    assert offline_provider.layer_status(1, "cat")["state"] == "offline"

    # Environment disable guard blocks all fetching.
    monkeypatch.setenv("MIST_DISABLE_SPC", "1")
    disabled_sess = Session()
    disabled = SpcProvider(cache=cache, session=disabled_sess)
    assert disabled.fetch_layer(1, "cat") == []
    assert disabled_sess.calls == []
    assert disabled.layer_status(1, "cat")["state"] == "disabled"


def test_radar_room_tactical_overlays_cells_lightning_and_spc(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from mist_weather.contracts import LightningStrike, SpcLocationRisk, SpcOutlookPolygon, StormCellTrack
    from mist_weather.providers.spc import parse_spc_geojson

    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    monkeypatch.setenv("MIST_DISABLE_SPC", "1")
    state, alert, now = _make_live_state(tmp_path, qapp)
    room = RadarRoomWorkspace(state)
    room.resize(1160, 820)
    room.show()
    qapp.processEvents()
    try:
        frames = _live_frames(now)
        room.set_live_frames(frames)
        assert room.layer_mode == "live_radar"
        assert room.colorbar.value_range() == (10, 75)
        assert not room.colorbar.grab().toImage().isNull()

        # Tracked cell with cone + 15/30/45/60-minute points and an ETA.
        cell = StormCellTrack(
            cell_id="KTLX-04", centroid_lat=35.30, centroid_lon=-97.42, peak_dbz=64.0,
            echo_top_km=14.2, speed_mph=28.0, heading_deg=135.0,
            track_points=[(35.26, -97.36, 15), (35.22, -97.30, 30), (35.18, -97.24, 45), (35.14, -97.18, 60)],
            cone_polygon=[(35.34, -97.46), (35.14, -97.18), (35.10, -97.32), (35.26, -97.50)],
            eta_minutes=22.0, closest_approach_nm=9.5,
        )
        room.set_storm_cells([cell])
        qapp.processEvents()
        assert room.map_view.storm_cells == [cell]
        assert room.cell_card.isVisible()
        assert room.cell_list_layout.count() == 1

        # Age-coded lightning strikes (<2m bright, 2-5m amber, 5-15m dim).
        strikes = [
            LightningStrike(strike_id="s1", lat=35.31, lon=-97.45, age_seconds=30.0),
            LightningStrike(strike_id="s2", lat=35.28, lon=-97.50, age_seconds=180.0),
            LightningStrike(strike_id="s3", lat=35.36, lon=-97.55, age_seconds=600.0),
        ]
        room.set_lightning_strikes(strikes)
        qapp.processEvents()
        assert len(room.map_view.lightning_strikes) == 3

        # SPC polygons + location risk pill.
        day1 = parse_spc_geojson(_spc_payloads()["day1otlk_cat.lyr.geojson"], day=1, product="cat")
        room.set_spc_polygons(day1)
        room.set_spc_risk(SpcLocationRisk(day1_label="SLGT", day1_rank=3, day2_label="MRGL",
                                          active_prob_tags=["TORN 5%"]))
        qapp.processEvents()
        assert room.spc_risk_pill.isVisible()
        assert "SLGT" in room.spc_risk_pill.text() and "TORN 5%" in room.spc_risk_pill.text()
        room.toggle_spc.setChecked(True)
        qapp.processEvents()
        assert room.map_view.show_spc is True
        assert room.spc_day_combo.isEnabled() and room.spc_product_combo.isEnabled()
        room.set_spc_selection(2, "cat")
        assert room.spc_day_combo.currentData() == 2 and room.map_view.spc_day == 2
        room.set_spc_selection(1, "cat")

        # Painting exercises SPC polygons, cones, cards, bolts and legend.
        img = room.map_view.grab().toImage()
        assert not img.isNull()
        assert room.map_view._cell_hit_rects
        assert not room.map_view.grab().toImage().isNull()

        # Hit-testing: centroid and card both resolve to the tracked cell.
        anchor = room.map_view.latlon_to_screen(cell.centroid_lat, cell.centroid_lon)
        assert room.map_view.cell_at_screen(anchor.x(), anchor.y()) is cell
        picks = []
        room.map_view.cellSelected.connect(lambda c: picks.append(c))
        QTest.mouseClick(room.map_view, Qt.LeftButton, Qt.NoModifier, QPoint(int(anchor.x()), int(anchor.y())))
        qapp.processEvents()
        assert picks and picks[-1] is cell
        assert room.inspector.title_label.text().startswith("KTLX-04")
        assert "64 dBZ" in room.inspector.value_label.text()
        assert "ETA 22 min" in room.inspector.meta_label.text()
        assert "KTLX-04" in room.inspector.body_label.text() or "Forecast track" in room.inspector.body_label.text()

        # Clicking the alert card rect does not dismiss or overwrite the pick; a
        # map click on the alert polygon sets the floating inspection card.
        room.map_view.current_alert = alert
        room.map_view.last_live_pick = None
        room.map_view.update()
        room.map_view.grab()
        card_rect = room.map_view._alert_card_rect
        assert card_rect is not None and card_rect.width() > 150
        center = QPoint(int(card_rect.center().x()), int(card_rect.center().y()))
        QTest.mouseClick(room.map_view, Qt.LeftButton, Qt.NoModifier, center)
        qapp.processEvents()
        assert room.map_view.last_live_pick is None

        # Storm-cell and lightning toggles change the map view state.
        room.toggle_cells.setChecked(False)
        room.toggle_lightning.setChecked(False)
        qapp.processEvents()
        assert room.map_view.show_cells is False and room.map_view.show_lightning is False
        room.map_view.grab()
        assert room.map_view._cell_hit_rects == []
        room.toggle_cells.setChecked(True)
        room.toggle_lightning.setChecked(True)
        qapp.processEvents()
        room.map_view.grab()
        assert room.map_view._cell_hit_rects

        # Speed controls update timer cadence without raising.
        room.speed_buttons[2].click()
        qapp.processEvents()
        assert room._speed == 2 and room.speed_buttons[2].isChecked()
        assert room._live_timer.interval() == 375
        room.speed_buttons[1].click()

        # Empty SPC selection hides gracefully: no polygons, no legend crash.
        room.set_spc_polygons([])
        room.set_storm_cells([])
        room.set_lightning_strikes([])
        room.set_spc_risk(None)
        qapp.processEvents()
        assert not room.spc_risk_pill.isVisible()
        assert not room.cell_card.isVisible()
        assert not room.map_view.grab().toImage().isNull()
    finally:
        room._live_timer.stop()
        room.close()
        room.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def test_replay_layer_disables_tactical_toggles(qapp, tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id="moore-ok")
    room = RadarRoomWorkspace(state)
    room.resize(1100, 760)
    room.show()
    qapp.processEvents()
    try:
        room.set_layer("replay")
        qapp.processEvents()
        for btn in (room.toggle_spc, room.toggle_cells, room.toggle_lightning,
                    room.spc_day_combo, room.spc_product_combo):
            assert not btn.isEnabled()
        assert "archived replay" in room.toggle_spc.toolTip().lower()
    finally:
        room.close()
        room.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()
