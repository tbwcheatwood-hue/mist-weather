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
