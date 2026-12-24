"""Regression tests from the UI/state audit: stale tactical state, syncing and shims."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mist_weather.contracts import (
    Place,
    RadarProduct,
    RhiTransect,
    SavedLocation,
    SpcMesoDiscussion,
    SpcOutlookDay,
    SpcOutlookPolygon,
    SplitPaneState,
    StormCellTrack,
    WatchImpact,
)
from mist_weather.state import AppState


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def _state(tmp_path) -> AppState:
    st = AppState(home=tmp_path, offline=True, place_id="denver-co")
    return st


def test_place_switch_clears_watch_impacts_and_spc_extras(qapp, tmp_path):
    st = _state(tmp_path)
    try:
        st.storm_cells = [StormCellTrack(cell_id="C1", centroid_lat=39.8, centroid_lon=-104.8,
                                         peak_dbz=60.0, speed_mph=20.0, heading_deg=90.0)]
        st.watch_impacts = [WatchImpact(cell_id="C1", location_id="denver-co", location_name="Denver, CO",
                                        eta_minutes=12.0, closest_approach_km=5.0)]
        st.spc_outlooks = [SpcOutlookDay(day=1, categories=[SpcOutlookPolygon(day=1, label="SLGT")])]
        st.spc_mds = [SpcMesoDiscussion(md_id="MD 1")]
        st.spc_polygons = [SpcOutlookPolygon(day=1, label="SLGT")]
        st.afd = {"office": "BOU", "text": "discussion"}
        st._spc_place_id = "old-place"
        st._cell_tracker_place_id = "old-place"
        seen: list[str] = []
        st.watchImpactsChanged.connect(lambda: seen.append("watch"))
        st.spcChanged.connect(lambda: seen.append("spc"))

        st.load_place(Place("boulder-co", "Boulder", "CO", 40.015, -105.27, "America/Denver"))

        assert st.storm_cells == []
        assert st.watch_impacts == []
        assert st.spc_outlooks == []
        assert st.spc_mds == []
        assert st.spc_polygons == []
        assert st.afd is None
        assert "watch" in seen and "spc" in seen
    finally:
        st.shutdown_live_feeds()


def test_watch_impacts_recompute_and_clear_when_no_cells(qapp, tmp_path):
    st = _state(tmp_path)
    try:
        cell = StormCellTrack(cell_id="C2", centroid_lat=39.8, centroid_lon=-104.9,
                              peak_dbz=60.0, speed_mph=20.0, heading_deg=90.0,
                              eta_minutes=15.0, closest_approach_nm=2.0)
        st.storm_cells = [cell]
        st._recompute_watch_impacts()
        assert st.watch_impacts
        assert all(w.cell_id == "C2" for w in st.watch_impacts)

        st._update_cells_from_volume(None)
        assert st.storm_cells == []
        assert st.watch_impacts == []
    finally:
        st.shutdown_live_feeds()


def test_saved_location_add_recomputes_watch_impacts(qapp, tmp_path):
    st = _state(tmp_path)
    try:
        st.storm_cells = [StormCellTrack(cell_id="C3", centroid_lat=39.85, centroid_lon=-104.95,
                                         peak_dbz=58.0, speed_mph=25.0, heading_deg=90.0,
                                         eta_minutes=10.0, closest_approach_nm=3.0)]
        seen: list[int] = []
        st.watchImpactsChanged.connect(lambda: seen.append(1))
        st.add_saved_location(SavedLocation(id="boulder-co", name="Boulder", region="CO",
                                            lat=40.015, lon=-105.27, timezone="America/Denver"))
        assert any(w.location_id == "boulder-co" for w in st.watch_impacts)
        assert seen
    finally:
        st.shutdown_live_feeds()


def test_radar_product_and_split_pane_sync_between_state_and_room(qapp, tmp_path):
    from mist_weather.ui.radar_room import RadarRoomWorkspace

    st = _state(tmp_path)
    room = RadarRoomWorkspace(st)
    try:
        room.set_product("CC")
        assert st.radar_product == RadarProduct.CC
        assert st.config.radar_product == "CC"

        st.set_radar_product("ZDR")
        assert room.product == "ZDR"

        room.set_split_pane(True, "CC", "ZDR", "CC+ZDR")
        assert st.split_pane.enabled is True
        assert st.split_pane.left_product == "CC"
        assert st.split_pane.right_product == "ZDR"
        assert st.split_pane.preset == "CC+ZDR"
    finally:
        room.close()
        st.shutdown_live_feeds()


def test_shims_export_new_api():
    import mist_weather.ui.radar_room as radar_shim
    import mist_weather.ui.storm_lab as storm_shim

    assert "RadarRoomWorkspace" in radar_shim.__all__
    assert "compute_rhi" in radar_shim.__all__
    assert "StormLabWorkspace" in storm_shim.__all__
    assert "voxelize_scan" in storm_shim.__all__
    assert "build_synthetic_volume" in storm_shim.__all__


def test_watch_list_ignores_late_worker_result_after_close(qapp):
    from mist_weather.ui.watch_list import WatchListDialog

    class _StubState:
        saved_locations: list = []
        offline = True

    dialog = WatchListDialog(_StubState())
    try:
        dialog._busy = True
        dialog._generation = 2
        stale_job = type("Job", (), {"_audit_generation": 1})()
        dialog._finish(stale_job, {"rows": [{"name": "Old", "temp": "70°F"}]})
        assert dialog._busy is True
        assert dialog._rows == []
        from PySide6.QtGui import QCloseEvent
        dialog.closeEvent(QCloseEvent())
        assert dialog._generation == 3
        assert dialog._busy is False
    finally:
        dialog.close()
