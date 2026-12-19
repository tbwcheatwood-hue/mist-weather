"""End-to-end state + main-window checks on the offscreen Qt platform."""
from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from mist_weather.providers.places import PLACES, SAMPLE_PLACE  # noqa: E402
from mist_weather.state import AppState  # noqa: E402
from mist_weather.ui.main_window import MainWindow  # noqa: E402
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
