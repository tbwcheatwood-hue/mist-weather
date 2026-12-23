"""Tests for the Storm Lab / render upgrade: live voxel ingest, dual-field,
clipping planes, RHI sync, adaptive raymarch and synthetic storm regimes."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from mist_weather.contracts import (
    QUALITY_GATE,
    QUALITY_NONE,
    RhiSlice,
    RhiTransect,
    StormCellTrack,
)
from mist_weather.radar.live_nexrad import make_test_volume
from mist_weather.radar.pack import (
    build_synthetic_volume,
    synthetic_bow_echo_volume,
    synthetic_bright_band_volume,
)


# ---------------------------------------------------------------------------
# Synthetic regimes
# ---------------------------------------------------------------------------
def test_synthetic_bow_echo_and_bright_band_volumes():
    qlcs = synthetic_bow_echo_volume(nx=40, ny=40, nz=16)
    winter = synthetic_bright_band_volume(nx=40, ny=40, nz=24)
    assert qlcs.regime == "qlcs" and winter.regime == "winter"
    assert np.nanmax(qlcs.dbz) >= 55.0
    assert np.nanmax(winter.dbz) <= 35.0
    # Unknown space is NaN with quality NONE.
    assert np.all(np.isfinite(qlcs.dbz) == (qlcs.quality == QUALITY_GATE))
    assert np.all(np.isnan(qlcs.dbz[qlcs.quality == QUALITY_NONE]))
    # Extra product arrays exist for dual-field rendering.
    for attr in ("velocity", "cc", "zdr", "kdp", "et", "vil", "hc"):
        arr = getattr(qlcs, attr)
        assert arr.shape == qlcs.dbz.shape
    # Winter bright band: reflectivity peak lives near ~3 km, not at the ground.
    z = np.linspace(winter.z_min_km, winter.z_max_km, winter.nz)
    peak_per_level = []
    for iz in range(winter.nz):
        row = winter.dbz[iz]
        peak_per_level.append(float(np.nanmax(row)) if np.any(np.isfinite(row)) else np.nan)
    peak_z = float(z[int(np.nanargmax(peak_per_level))])
    assert 2.0 <= peak_z <= 4.5
    # Above the melting layer CC is high; in the melting layer it drops.
    def _cc_at(iz):
        row = winter.cc[iz]
        fin = row[np.isfinite(row)]
        return float(fin.mean()) if fin.size else float("nan")
    upper = [v for v in (_cc_at(iz) for iz in range(0, max(1, winter.nz // 4))) if np.isfinite(v)]
    band = [v for v in (_cc_at(iz) for iz in range(winter.nz // 3, winter.nz // 2 + 1)) if np.isfinite(v)]
    assert not upper or not band or min(upper) >= min(band) - 0.05
    # Product-specific copy keeps metadata and copies the requested field.
    vel = build_synthetic_volume("qlcs", nx=32, ny=32, nz=12, product="VEL")
    assert vel.scan.product == "velocity"
    assert np.nanmax(np.abs(vel.dbz)) > 10.0
    assert vel.dbz.shape == (12, 32, 32)
    with pytest.raises(ValueError):
        build_synthetic_volume("hurricane")


# ---------------------------------------------------------------------------
# Live ingest (vectorized voxelizer)
# ---------------------------------------------------------------------------
def _fake_radials():
    rng = np.random.default_rng(7)
    radials = []
    for elev in (0.5, 1.5):
        for az in range(0, 360, 30):
            gates = 180
            vals = np.full(gates, np.nan, dtype=np.float32)
            core = np.exp(-((np.arange(gates) * 0.25 - 16.0) / 6.0) ** 2)
            vals[core > 0.15] = (10.0 + 55.0 * core[core > 0.15]).astype(np.float32)
            radials.append({
                "azimuth": float(az), "elevation": float(elev),
                "gate_spacing_km": 0.25, "first_gate_km": 2.125,
                "gate_count": gates, "reflectivity": vals,
                "velocity": (vals - 30.0).astype(np.float32),
            })
    return radials


def test_voxelize_radials_vectorized_grid_and_gate_quality():
    from mist_weather.ui.storm_lab.live_ingest import voxelize_radials

    res = voxelize_radials(
        _fake_radials(), station_id="KTST", lat=35.3, lon=-97.3,
        elevation_m=350.0, scan_time=datetime(2026, 5, 20, 20, 0, tzinfo=timezone.utc),
        product="reflectivity", nx=40, ny=40, nz=16, max_range_km=120.0,
    )
    v = res.volume
    assert v.dbz.shape == (16, 40, 40)
    assert res.gate_count > 0
    assert np.any(v.quality == QUALITY_GATE)
    assert np.any(np.isnan(v.dbz))
    assert np.all(np.isfinite(v.dbz) == (v.quality == QUALITY_GATE))
    assert float(np.nanmax(v.dbz)) > 50.0
    assert v.scan.sweeps
    assert res.tensor.shape == (16, 40, 40)
    # Velocity ingestion takes the nearest gate and preserves sign.
    vres = voxelize_radials(
        _fake_radials(), station_id="KTST", lat=35.3, lon=-97.3,
        product="velocity", nx=40, ny=40, nz=16, max_range_km=120.0,
    )
    assert vres.volume.scan.product == "velocity"
    assert np.nanmin(vres.volume.dbz) < 0.0
    with pytest.raises(ValueError):
        voxelize_radials([], station_id="KTST", lat=0, lon=0)


def test_voxelize_scan_accepts_live_scan_and_crops_to_cells():
    from mist_weather.ui.storm_lab.live_ingest import voxelize_scan

    scan = make_test_volume("KTLX", nx=40, ny=40, nz=16)
    res = voxelize_scan(scan)
    assert res.volume is scan.volume
    assert res.gate_count > 0
    # Cell on the north-east side of the radar box crops the grid.
    cell = StormCellTrack(
        cell_id="c1", centroid_lat=float(scan.volume.lat_max) - 0.15,
        centroid_lon=float(scan.volume.lon_max) - 0.15,
    )
    cropped = voxelize_scan(scan, cells=[cell], padding_km=10.0)
    assert cropped.cropped is True
    assert cropped.volume.ny < scan.volume.ny or cropped.volume.nx < scan.volume.nx
    assert cropped.volume.dbz.shape == (scan.volume.nz, cropped.volume.ny, cropped.volume.nx)
    # Cropping keeps the data and bounds consistent.
    assert cropped.volume.lat_max <= scan.volume.lat_max + 1e-6
    assert cropped.volume.lon_min >= scan.volume.lon_min - 1e-6
    # No relevant cells -> original volume.
    far = StormCellTrack(cell_id="far", centroid_lat=-80.0, centroid_lon=120.0)
    same = voxelize_scan(scan, cells=[far])
    assert same.cropped is False
    # Raw radial mapping input also works.
    raw = {
        "station_id": "KTST", "lat": 35.3, "lon": -97.3, "elevation_m": 350.0,
        "radials": _fake_radials(),
    }
    raw_res = voxelize_scan(raw, nx=40, ny=40, nz=16)
    assert raw_res.volume.nx == 40 and raw_res.gate_count > 0


# ---------------------------------------------------------------------------
# GL widget API (works without an OpenGL context)
# ---------------------------------------------------------------------------
def test_gl_widget_dual_field_clip_planes_rhi_and_adaptive_api():
    from mist_weather.render.gl_volume import FRAGMENT_SHADER, VolumeRenderWidget

    for token in ("uTint", "uDualField", "uClipMin", "uClipMax", "uRhiSlice",
                  "uRhiEnabled", "uRhiOrigin", "uRhiNormal"):
        assert token in FRAGMENT_SHADER
    _qapp()
    vol = build_synthetic_volume("qlcs", nx=24, ny=24, nz=10)
    w = VolumeRenderWidget()
    w.set_volume(vol)
    w.set_clip_planes(x=(0.1, 0.8), y=(0.0, 0.6), z=0.9)
    planes = w.clip_planes()
    assert planes["x"] == pytest.approx((0.1, 0.8))
    assert planes["y"] == pytest.approx((0.0, 0.6))
    assert planes["z"] == pytest.approx((0.0, 0.9))
    w.set_clip_planes(x=(-1.0, 2.0))
    assert w.clip_planes()["x"] == pytest.approx((0.0, 1.0))
    w.set_clip_planes(reset=True)
    assert w.clip_planes()["x"] == pytest.approx((0.0, 1.0))
    # Dual field accepts velocity / shear / cc and falls back to off.
    w.set_dual_field("velocity", mix=0.5)
    assert w.dual_field() == "velocity"
    rgba = w._build_tint_rgba(vol)
    assert rgba is not None and rgba.shape == (vol.ny, vol.nz, vol.nx, 4)
    w.set_dual_field("cc")
    assert w._build_tint_rgba(vol) is not None
    w.set_dual_field("shear")
    assert w._build_tint_rgba(vol) is not None
    w.set_dual_field("nonsense")
    assert w.dual_field() == "off"
    # Secondary volume tint.
    w.set_dual_field("velocity", volume=vol)
    assert w.dual_volume() is vol
    w.set_dual_field("off")
    # RHI transect sync.
    tr = RhiTransect(start_lat=35.1, start_lon=-97.8, end_lat=35.5,
                     end_lon=-97.4, active=True)
    sl = RhiSlice(product="REF", distances_km=[0, 5], heights_km=[0.5, 5.0],
                  values=[[40.0, 30.0], [20.0, 10.0]])
    w.set_rhi_transect(tr, sl)
    assert w.rhi_transect() is tr and w.rhi_slice() is sl
    assert w.rhi_clip() is True
    assert w._build_rhi_rgba() is not None
    # Adaptive raymarch budget.
    assert w.adaptive_step_budget(interactive=False) >= 80.0
    assert w.adaptive_step_budget(interactive=True) == 64.0
    assert w.render_scale() == 1.0
    w.set_interactive(True)
    assert w.render_scale() == 0.5
    w.set_interactive(False)
    assert w.render_scale() == 1.0
    w.close()


# ---------------------------------------------------------------------------
# Fallback parity
# ---------------------------------------------------------------------------
def _qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_fallback_dual_field_clipping_and_rhi_slice_parity():
    from mist_weather.render.fallback import FallbackSliceWidget

    _qapp()
    vol = build_synthetic_volume("qlcs", nx=32, ny=32, nz=14)
    w = FallbackSliceWidget()
    w.resize(520, 360)
    w.set_volume(vol)
    base = w._rgba.copy()
    assert base.shape[0] == vol.nz and base.shape[1] == vol.nx
    # Clipping box blanks columns/rows outside the kept fractions.
    w.set_clip_planes(x=(0.3, 0.7), y=(0.0, 0.5))
    clipped = w._rgba
    assert int(np.count_nonzero(clipped[..., 3])) < int(np.count_nonzero(base[..., 3]))
    # Top half (above 0.5 fraction) must be transparent.
    mid = clipped.shape[0] // 2
    assert int(np.count_nonzero(clipped[mid + 1:, :, 3])) == 0
    w.set_clip_planes(reset=True)
    # Dual-field tint changes RGB where echoes exist but keeps the mask.
    w.set_dual_field("velocity", mix=0.8)
    tinted = w._rgba
    assert tinted.shape == base.shape
    assert np.array_equal(tinted[..., 3] > 0, base[..., 3] > 0)
    assert not np.array_equal(tinted[..., :3], base[..., :3])
    w.set_dual_field("cc", mix=0.8)
    assert w._rgba.shape == base.shape
    w.set_dual_field("off")
    # RHI transect slice renders as the cross-section image.
    tr = RhiTransect(start_lat=35.1, start_lon=-97.8, end_lat=35.5, end_lon=-97.4, active=True)
    sl = RhiSlice(product="REF", distances_km=[0, 5, 10, 15],
                  heights_km=[0.5, 4.0, 8.0],
                  values=[[45.0, 40.0, 20.0, None], [35.0, 30.0, 15.0, None], [10.0, 8.0, None, None]])
    w.set_rhi_transect(tr, sl)
    assert w.rhi_transect() is tr and w.rhi_slice() is sl
    assert w.rhi_clip() is True
    assert w._rgba.shape == (3, 4, 4)
    assert w._rgba[0, 0, 3] > 0 and w._rgba[2, 3, 3] == 0
    w.set_rhi_transect(None, None)
    # Adaptive API parity.
    assert w.adaptive_step_budget(interactive=True) < w.adaptive_step_budget(interactive=False)
    w.set_interactive(True)
    assert w.render_scale() == 1.0
    # Painting works with the upgraded state.
    w.set_dual_field("velocity", mix=0.6)
    w.set_rhi_transect(tr, sl)
    w.grab()
    assert w.last_frame_ms >= 0.0
    # Live volume renders in fallback.
    live = make_test_volume("KTLX", nx=24, ny=24, nz=10)
    w.set_rhi_transect(None, None)
    w.set_volume(live.volume)
    w.grab()
    assert w.volume() is live.volume
    w.close()
