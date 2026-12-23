"""Dual-pol products, split-pane sync, RHI slicing, cell tracking and GL fallback."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from mist_weather.contracts import (
    QUALITY_GATE,
    QUALITY_NONE,
    DerivedVolume,
    RadarScan,
    RadarProduct,
    RhiTransect,
    StormCellTrack,
)
from mist_weather.radar import colormap
from mist_weather.radar.storm_cells import (
    StormCellTracker,
    attach_lightning_jump,
    build_fan_cones,
    compute_watch_impacts,
    lightning_jump_rate,
    point_in_polygon,
)
from mist_weather.ui.radar import split_view, timeline
from mist_weather.ui.radar.canvas import cpu_lut_apply, gl_sweep_available
from mist_weather.ui.radar.cross_section import (
    compute_rhi,
    compute_rhi_from_tilts,
    rhi_to_rgba_slice,
    transect_from_points,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _volume(nz=8, ny=12, nx=14, *, cc=None, velocity=None):
    z = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    q = np.zeros((nz, ny, nx), dtype=np.uint8)
    # A hot core in the middle of the grid at the lowest two levels.
    z[:3, 4:8, 5:9] = 60.0
    z[:7, 5:7, 6:8] = 45.0
    q[:, 4:8, 5:9] = QUALITY_GATE
    q[:7, 5:7, 6:8] = QUALITY_GATE
    comp = np.nanmax(z, axis=0)
    comp_q = (comp >= 0).astype(np.uint8) * QUALITY_GATE
    scan = RadarScan(
        frame_id="TEST-1", station="KTLX", lat=35.33, lon=-97.28, elevation_m=369.0,
        scan_time=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc), volume_id="V1",
    )
    vol = DerivedVolume(
        scan=scan, frame_id="TEST-1", lat_min=35.1, lat_max=35.5, lon_min=-97.6, lon_max=-97.0,
        z_min_km=0.5, z_max_km=18.0, nx=nx, ny=ny, nz=nz, dx_km=4.0, dy_km=4.0, dz_km=1.0,
        dbz=z, quality=q, gate_azimuth_deg=np.full_like(z, np.nan),
        gate_range_km=np.full_like(z, np.nan), gate_sweep=np.full_like(z, -1, dtype=np.int16),
        composite_dbz=comp, composite_quality=comp_q,
        composite_source_sweep=np.zeros((ny, nx), dtype=np.int16),
    )
    if cc is not None:
        vol.cc = cc
    if velocity is not None:
        vol.velocity = velocity
    return vol


def test_all_products_have_ramps_legends_and_nodata_handling():
    values = np.array([float("nan"), 0.5, 1.0], dtype=np.float32)
    for prod in RadarProduct:
        stops = colormap.product_stops(prod)
        assert len(stops) >= 2
        rgb = colormap.product_to_rgb(prod, values)
        assert rgb.shape == (3, 3)
        assert rgb[0].tolist() == [0, 0, 0]  # NaN transparent black
        entries = colormap.product_legend_entries(prod)
        assert len(entries) >= 1
        assert len(colormap.product_colorbar_stops(prod)) >= 2
        assert len(colormap.product_legend_ticks(prod)) >= 1
    assert colormap.normalize_product("Base Velocity") == RadarProduct.VEL
    assert colormap.normalize_product("correlation coefficient") == RadarProduct.CC
    assert colormap.normalize_product("whatever") == RadarProduct.REF


def test_cc_tds_highlight_and_rf_purple():
    cc = np.array([[0.95, 0.70, 0.98], [0.99, 0.60, 0.90]], dtype=np.float32)
    dbz = np.array([[50.0, 62.0, 10.0], [30.0, 55.0, 20.0]], dtype=np.float32)
    mask = colormap.tds_mask(cc, dbz)
    assert mask.tolist() == [[False, True, False], [False, True, False]]
    spaced_cc = np.full((5, 5), 0.95, dtype=np.float32)
    spaced_dbz = np.full((5, 5), 55.0, dtype=np.float32)
    spaced_cc[1, 1] = 0.7
    spaced_cc[3, 3] = 0.65
    hits = colormap.locate_tds(spaced_cc, spaced_dbz)
    assert len(hits) == 2
    q = np.full(cc.shape, QUALITY_GATE, dtype=np.uint8)
    rgba = colormap.product_to_rgba_image("CC", cc, q, dbz=dbz)
    assert tuple(rgba[0, 1, :3]) == colormap.TDS_COLOR
    rf = np.array([[True, False, False], [False, False, False]])
    rgba_rf = colormap.product_to_rgba_image("VEL", np.zeros((2, 3), dtype=np.float32), q, rf_mask=rf)
    assert tuple(rgba_rf[0, 0, :3]) == colormap.RF_PURPLE
    assert rgba_rf[0, 1, 3] > 0


def test_velocity_dealiasing_and_derived_products():
    raw = np.array([100.0, -100.0, 30.0, float("nan")], dtype=np.float32)
    out = colormap.dealias_velocity(raw, 80.0)
    assert out[0] == pytest.approx(-60.0)
    assert out[1] == pytest.approx(60.0)
    assert out[2] == pytest.approx(30.0)
    assert np.isnan(out[3])
    vol = _volume()
    et = colormap.derived_product_volume(vol, "ET")
    vil = colormap.derived_product_volume(vol, "VIL")
    assert et.shape == (12, 14) and np.nanmax(et) > 10.0
    assert vil.shape == (12, 14) and np.nanmax(vil) > 0.0
    assert colormap.derived_product_volume(vol, "CC") is None


def test_split_view_presets_and_bounds_sync():
    ctrl = split_view.SplitPaneController()
    pair = ctrl.apply_preset("REF+SRV")
    assert pair == ("REF", "SRV")
    assert ctrl.pane.enabled and ctrl.pane.left_product == "REF" and ctrl.pane.right_product == "SRV"
    assert ctrl.apply_preset("BOGUS") is None
    assert set(split_view.SPLIT_PRESETS) == {"REF+SRV", "CC+ZDR", "REF+KDP"}
    b = (35.0, -97.5, 35.5, -97.0)
    assert split_view.sync_bounds(b, (100, 100), (100, 100)) == b
    mapped = split_view.sync_bounds(b, (100, 100), (200, 100))
    assert mapped is not None and mapped[2] - mapped[0] == pytest.approx(1.0)
    ctrl.set_bounds(b)
    ctrl.set_crosshair(35.2, -97.2)
    assert ctrl.to_state().crosshair_lat == 35.2
    left_w, right_x = split_view.split_rect(400.0, 0.5, 4.0)
    assert left_w == pytest.approx(200.0) and right_x == pytest.approx(204.0)


def test_timeline_loop_and_blend():
    assert timeline.loop_indices(5) == [0, 1, 2, 3, 4]
    assert timeline.next_frame(4, 5, 1) == 4
    a = np.zeros((2, 2, 4), dtype=np.uint8)
    b = np.full((2, 2, 4), 200, dtype=np.uint8)
    half = timeline.temporal_blend(a, b, 0.5)
    assert half[0, 0, 0] == 100
    assert timeline.temporal_blend(a, None, 0.4) is a or np.array_equal(timeline.temporal_blend(a, None, 0.4), a)


def test_rhi_compute_slice_and_render_transect():
    vol = _volume()
    tr = RhiTransect(start_lat=35.15, start_lon=-97.55, end_lat=35.45, end_lon=-97.05,
                     product="REF", active=True)
    rhi = compute_rhi(vol, tr, product="REF", n_dist=24, n_height=16)
    assert rhi.product == "REF" and len(rhi.heights_km) == 16 and len(rhi.distances_km) == 24
    flat = [v for row in rhi.values for v in row if v is not None]
    assert flat and max(flat) == pytest.approx(60.0)
    rgba = rhi_to_rgba_slice(rhi)
    assert rgba.shape == (16, 24, 4)
    assert np.any(rgba[..., 3] > 0)
    # Empty volume stays explicit: all None, never zero-filled clear air.
    empty = compute_rhi(None, tr)
    assert all(v is None for row in empty.values for v in row) if empty.values else empty.detail
    # Tilt stack RHI samples nearest beam height.
    grid = np.full((12, 14), 30.0, dtype=np.float32)
    tilts = [(0.5, grid), (2.4, grid + 10.0), (5.0, grid + 20.0)]
    stack = compute_rhi_from_tilts(tilts, tr, product="REF", n_dist=12, n_height=10)
    assert stack.values and any(v is not None for row in stack.values for v in row)
    assert transect_from_points(35.0, -97.0, 35.1, -97.1).length_km() > 10.0


def test_tracker_extended_metrics_cones_and_impacts():
    vol = _volume()
    tr = StormCellTracker("KTLX")
    tracks = tr.update(vol, scan_time=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc))
    assert tracks
    cell = tracks[0]
    assert cell.vil > 0
    assert [c.lead_minutes for c in cell.impact_cones] == [15, 30, 45, 60]
    assert cell.motion_u_kt or cell.motion_v_kt or cell.speed_mph >= 0
    tracks = tr.update(vol, scan_time=datetime(2026, 6, 1, 12, 5, tzinfo=timezone.utc))
    assert tracks[0].cell_id == cell.cell_id
    impacts = compute_watch_impacts(tracks, [("loc-1", "Home", 35.35, -97.25)])
    assert impacts and impacts[0].location_id == "loc-1"
    assert tracks[0].watch_impacts
    cones = build_fan_cones(35.0, -97.0, 30.0, 90.0)
    assert len(cones) == 4 and len(cones[0].polygon) >= 4
    assert all(isinstance(c, object) and c.polygon for c in cones)
    square = [(34.5, -97.5), (35.5, -97.5), (35.5, -96.5), (34.5, -96.5)]
    assert point_in_polygon(35.0, -97.0, square)
    assert not point_in_polygon(40.0, -97.0, square)


def test_lightning_jump_rate_and_attach():
    now = 10_000.0
    # Quiet baseline, then a burst: 8 strikes in the last 5 minutes.
    quiet = [now - 25 * 60, now - 20 * 60]
    burst = [now - 280, now - 240, now - 200, now - 160, now - 120, now - 80, now - 40, now - 5]
    rate, jumped = lightning_jump_rate(quiet + burst, now, window_minutes=5, baseline_minutes=30)
    assert rate == pytest.approx(8 / 5)
    assert jumped
    rate_small, jumped_small = lightning_jump_rate([now - 30], now, window_minutes=5)
    assert rate_small <= 1.0 and not jumped_small
    track = StormCellTrack(cell_id="X-1", centroid_lat=35.0, centroid_lon=-97.0)
    attach_lightning_jump([track], [(35.01, -97.01, t) for t in quiet + burst], now_ts=now, radius_km=15.0)
    assert track.lightning_jump_flag and track.lightning_jump_rate > 1.0


def test_cpu_lut_fallback_matches_gl_contract_and_cell_detail(qapp):
    assert isinstance(gl_sweep_available(), bool)
    lut = np.zeros((256, 1, 4), dtype=np.uint8)
    lut[:, 0, 0] = 255
    lut[:, 0, 3] = 255
    vals = np.array([[0.0, 50.0, 100.0, np.nan]], dtype=np.float32)
    out = cpu_lut_apply(vals, lut.reshape(256, 4), 0.0, 100.0, 0.5)
    assert out.shape == (1, 4, 4)
    assert out[0, 1, 3] == 127
    assert out[0, 3, 3] == 0

    from mist_weather.ui.cell_detail import CellDetailCard
    card = CellDetailCard()
    track = StormCellTrack(
        cell_id="KTLX-01", centroid_lat=35.3, centroid_lon=-97.4, peak_dbz=62.0, echo_top_km=13.0,
        speed_mph=30.0, heading_deg=90.0, vil=48.0, mesh_in=1.75, gate_to_gate_shear_kt=70.0,
        cc_drop=True, min_cc=0.72, lightning_jump_rate=4.0, lightning_jump_flag=True,
    )
    card.set_cell(track, "Moore, OK")
    text = card.metrics_label.text()
    assert "VIL 48" in text and "MESH 1.8" in text and "CC drop" in text and "JUMP" in text
    emitted = []
    card.openInStormLab.connect(lambda c: emitted.append(c))
    card.open_button.click()
    assert emitted == [track]
    card.clear()


def test_workspace_product_split_and_rhi_wiring(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    from mist_weather.state import AppState
    from mist_weather.ui.radar_room import RadarRoomWorkspace

    state = AppState(home=tmp_path, offline=True, place_id="moore-ok")
    room = RadarRoomWorkspace(state)
    try:
        room.set_layer("replay")
        room.resize(1200, 800)
        visible_products = [room.product_combo.itemData(i) for i in range(room.product_combo.count())]
        assert visible_products == [p.value for p in RadarProduct]
        room.set_product("CC")
        assert room.product == "CC" and room.map_view.product == "CC"
        assert room.legend.product == "CC"
        assert state.config.radar_product == "CC"
        room.set_split_pane(True, "REF", "SRV", "REF+SRV")
        assert room.map_view.split_products == ("REF", "SRV")
        assert state.config.split_pane_enabled is True
        assert state.config.split_left_product == "REF"
        room.set_split_pane(False)
        assert room.map_view.split_products is None
        room.rhi_button.setChecked(True)
        assert room.map_view.rhi_mode is True
        tr = RhiTransect(start_lat=35.15, start_lon=-97.55, end_lat=35.45, end_lon=-97.05,
                         product="REF", active=True)
        emitted = []
        room.rhiTransectChanged.connect(lambda t: emitted.append(t))
        room.map_view.rhi_transect = tr
        room._on_rhi_transect(tr)
        assert emitted == [tr]
        # Map paints cleanly with split products and the RHI overlay shown.
        room.map_view.set_split_products("REF", "SRV")
        room.map_view.resize(600, 400)
        room.map_view.grab()
        room.rhi_button.setChecked(False)
        assert room.map_view.rhi_mode is False
    finally:
        room.close()
