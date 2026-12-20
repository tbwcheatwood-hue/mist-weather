"""Radar Room loop controls, cell detail card and offline radar cache tests."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mist_weather.contracts import LiveRadarTileFrame, StormCellTrack
from mist_weather.radar import live_tiles
from mist_weather.ui.cell_detail import CellDetailCard


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


class _FailingSession:
    def get(self, *args, **kwargs):
        raise OSError("network unavailable")


class _OkResponse:
    status_code = 200
    ok = True

    def __init__(self, payload=None, content=b""):
        self._payload = payload
        self.content = content

    def json(self):
        return self._payload


def _frames(now):
    return [
        LiveRadarTileFrame("rv-1", now, "https://tile.test/{z}/{x}/{y}.png", "rainviewer", "10:00 UTC"),
        LiveRadarTileFrame("rv-2", now, "https://tile.test/{z}/{x}/{y}.png", "rainviewer", "10:05 UTC"),
        LiveRadarTileFrame("rv-3", now, "https://tile.test/{z}/{x}/{y}.png", "rainviewer", "10:10 UTC +nowcast",
                           is_forecast=True),
    ]


def test_live_frames_index_caches_and_falls_back_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_CACHE_DIR", str(tmp_path / "cache"))
    now = datetime(2026, 6, 19, 10, 10, tzinfo=timezone.utc)
    frames = _frames(now)
    live_tiles.save_cached_frames(frames)
    cached = live_tiles.fetch_live_radar_frames(
        session=_FailingSession(), now=now, cache=None, allow_cache=True,
    )
    assert [f.frame_id for f in cached] == ["rv-1", "rv-2", "rv-3"]
    assert all("cached" in f.label.lower() for f in cached)
    assert all("cached" in f.attribution.lower() for f in cached)
    # Fresh network success updates the cache.
    payload = {
        "host": "https://tilecache.rainviewer.com",
        "radar": {"past": [{"time": int(now.timestamp()), "path": "/v2/radar/abc"}], "nowcast": []},
    }
    live = live_tiles.fetch_live_radar_frames(
        session=type("S", (), {"get": lambda self, *a, **k: _OkResponse(payload=payload)})(),
        now=now, cache=None,
    )
    assert live and live[0].frame_id == f"rainviewer-{int(now.timestamp())}"
    assert "cached" not in live[0].label.lower()


def test_tile_cache_serves_stale_bytes_when_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_CACHE_DIR", str(tmp_path / "cache"))
    frame = _frames(datetime(2026, 6, 19, 10, 0, tzinfo=timezone.utc))[0]

    class _Session:
        def get(self, *args, **kwargs):
            return _OkResponse(content=b"PNGDATA")

    assert live_tiles.fetch_radar_tile_bytes(frame, 1, 2, 3, session=_Session()) == b"PNGDATA"
    # Network down: stale cached bytes are served instead of b"".
    assert live_tiles.fetch_radar_tile_bytes(frame, 1, 2, 3, session=_FailingSession()) == b"PNGDATA"
    assert live_tiles.cached_radar_tile_bytes(frame, 1, 2, 3) == b"PNGDATA"


def test_cell_detail_card_formats_fields_and_clears(qapp):
    card = CellDetailCard()
    cell = StormCellTrack(
        cell_id="CELL-7", centroid_lat=35.3, centroid_lon=-97.5, peak_dbz=58.0,
        echo_top_km=12.4, speed_mph=32.0, heading_deg=225.0, eta_minutes=14.0,
        closest_approach_nm=3.2,
    )
    card.set_cell(cell, "Moore, OK")
    assert card.isVisible() or card.title_label.text().startswith("CELL-7")
    assert "12.4 km" in card.meta_label.text() and "32 mph" in card.meta_label.text()
    assert "14 min" in card.meta_label.text() and "3.2 nm" in card.meta_label.text()
    assert "SW" in card.meta_label.text()
    card.clear()
    assert card.cell is None


def test_radar_room_loop_speed_controls_and_cell_selection(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    from mist_weather.state import AppState
    from mist_weather.ui.radar_room import RadarRoomWorkspace

    state = AppState(home=tmp_path, offline=True, place_id="moore-ok")
    state.offline = False
    room = RadarRoomWorkspace(state)
    room.resize(1160, 800)
    room.show()
    qapp.processEvents()
    try:
        now = datetime(2026, 6, 19, 12, 10, tzinfo=timezone.utc)
        room.set_layer("live_radar")
        room.set_live_frames(_frames(now))
        assert set(room.speed_buttons) == {0.5, 1.0, 2.0}
        room.speed_buttons[0.5].click()
        assert room._speed == 0.5 and room._live_timer.interval() == 1500
        room.speed_buttons[2.0].click()
        assert room._speed == 2.0 and room._live_timer.interval() == 375
        room.speed_buttons[1.0].click()
        assert room._speed == 1.0

        cell = StormCellTrack(cell_id="CELL-1", centroid_lat=35.3, centroid_lon=-97.5,
                              peak_dbz=55.0, echo_top_km=11.0, speed_mph=25.0, heading_deg=90.0)
        room.map_view.set_storm_cells([cell])
        room._on_cell_selected(cell)
        assert room.cell_detail.cell is cell
        assert "CELL-1" in room.cell_detail.title_label.text()
        room._on_cell_selected(None)
        assert room.cell_detail.cell is None
        assert room.map_view.selected_cell is None
    finally:
        room.close()
        room.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        qapp.processEvents()


@pytest.mark.parametrize("paused", [True])
def test_room_hide_stops_live_timer(qapp, tmp_path, monkeypatch, paused):
    assert paused
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    from mist_weather.state import AppState
    from mist_weather.ui.radar_room import RadarRoomWorkspace

    state = AppState(home=tmp_path, offline=True, place_id="moore-ok")
    state.offline = False
    room = RadarRoomWorkspace(state)
    room.show()
    qapp.processEvents()
    try:
        now = datetime(2026, 6, 19, 12, 10, tzinfo=timezone.utc)
        room.set_layer("live_radar")
        room.set_live_frames(_frames(now))
        room.btn_play.click()
        assert room._live_timer.isActive()
        room.hide()
        qapp.processEvents()
        assert not room._live_timer.isActive()
    finally:
        room.close()
        room.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        qapp.processEvents()
