"""Regression tests for Storm Lab ingest, RHI colour ramps and GL resource state."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from mist_weather.contracts import RhiSlice, StormCellTrack
from mist_weather.ui.storm_lab.live_ingest import crop_volume_to_cells, voxelize_radials, voxelize_scan


def _qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _radials(*, with_velocity: bool = True):
    radials = []
    for az in (0.0, 90.0, 180.0, 270.0):
        radial = {
            "elevation": 0.5, "azimuth": az, "gate_spacing_km": 1.0,
            "first_gate_km": 1.0, "reflectivity": np.linspace(10.0, 60.0, 80, dtype=np.float32),
        }
        if with_velocity:
            radial["velocity"] = np.linspace(-25.0, 25.0, 80, dtype=np.float32)
        radials.append(radial)
    return radials


def test_velocity_voxelizer_never_substitutes_reflectivity():
    # Reflectivity-only radials must not turn into a fabricated velocity field.
    with pytest.raises(ValueError):
        voxelize_radials(
            _radials(with_velocity=False), station_id="KTST", lat=35.3, lon=-97.3,
            product="velocity", nx=24, ny=24, nz=8, max_range_km=80.0,
        )
    # Real velocity radials still voxelize normally.
    res = voxelize_radials(
        _radials(with_velocity=True), station_id="KTST", lat=35.3, lon=-97.3,
        product="velocity", nx=24, ny=24, nz=8, max_range_km=80.0,
    )
    assert res.gate_count > 0
    assert np.nanmin(res.volume.dbz) < 0.0


def test_voxelize_scan_dict_uses_meta_station_and_iso_time():
    raw = {
        "station_id": "KTST", "lat": 35.3, "lon": -97.3, "elevation_m": 350.0,
        "product": "reflectivity", "scan_time": "2026-06-18T17:55:00Z",
        "radials": _radials(),
    }
    res = voxelize_scan(raw, nx=24, ny=24, nz=8)
    assert res.volume.scan.station == "KTST"
    assert res.volume.scan.scan_time == datetime(2026, 6, 18, 17, 55, tzinfo=timezone.utc)
    assert res.volume.frame_id.startswith("live-KTST-20260618175500")


def test_crop_bounds_follow_original_grid_endpoints():
    raw = {
        "station_id": "KTST", "lat": 35.3, "lon": -97.3, "elevation_m": 350.0,
        "radials": _radials(),
    }
    base = voxelize_scan(raw, nx=32, ny=32, nz=8).volume
    base.dbz[:] = 30.0
    base.quality[:] = 1
    cell = StormCellTrack(cell_id="c1", centroid_lat=35.35, centroid_lon=-97.25)
    cropped, changed = crop_volume_to_cells(base, [cell], padding_km=5.0)
    assert changed is True
    assert cropped.lat_min >= base.lat_min - 1e-6 and cropped.lat_max <= base.lat_max + 1e-6
    assert cropped.lon_min >= base.lon_min - 1e-6 and cropped.lon_max <= base.lon_max + 1e-6
    # Moving one crop row/col must equal one original grid step, not ny-wide step.
    step_lat = (base.lat_max - base.lat_min) / (base.ny - 1)
    # Find y0 by matching lat_min to an original grid latitude.
    frac = (cropped.lat_min - base.lat_min) / (base.lat_max - base.lat_min) * (base.ny - 1)
    assert frac == pytest.approx(round(frac), abs=1e-4)
    frac_max = (cropped.lat_max - base.lat_min) / (base.lat_max - base.lat_min) * (base.ny - 1)
    assert frac_max == pytest.approx(round(frac_max), abs=1e-4)
    assert cropped.ny == round(frac_max) - round(frac) + 1
    assert step_lat > 0


def test_rhi_uses_product_colour_ramp_in_gl_and_fallback():
    from mist_weather.radar.colormap import product_to_rgb
    from mist_weather.render.fallback import FallbackSliceWidget
    from mist_weather.render.gl_volume import VolumeRenderWidget

    _qapp()
    values = [[0.99, 0.75, None], [0.55, 0.32, 0.85]]
    sl = RhiSlice(product="CC", values=values, distances_km=[0, 1, 2], heights_km=[0, 1], units="")
    arr = np.array([[0.99, 0.75, np.nan], [0.55, 0.32, 0.85]], dtype=np.float32)
    expected = product_to_rgb("CC", arr)

    fb = FallbackSliceWidget()
    fb.set_rhi_transect(object(), sl)
    fb_rgba = fb._rhi_slice_rgba()
    assert fb_rgba is not None
    assert np.array_equal(fb_rgba[..., :3][np.isfinite(arr)], expected[np.isfinite(arr)])
    assert int(fb_rgba[0, 2, 3]) == 0

    gl = VolumeRenderWidget()
    gl._rhi_slice = sl
    gl_rgba = gl._build_rhi_rgba()
    assert gl_rgba is not None
    assert np.array_equal(gl_rgba[..., :3][np.isfinite(arr)], expected[np.isfinite(arr)])
    assert int(gl_rgba[0, 2, 3]) == 0


def test_gl_destroy_textures_clears_rhi_and_cached_state():
    from mist_weather.render.gl_volume import VolumeRenderWidget

    _qapp()
    w = VolumeRenderWidget()
    w._tex_rhi_dims = (4, 4)
    w._rgba_rhi = np.zeros((4, 4, 4), dtype=np.uint8)
    w._tex_rhi_slice_obj = object()
    w._tex_rhi_key = ("x",)
    w._destroy_textures()
    assert w._tex_rhi_dims is None
    assert w._rgba_rhi is None
    assert w._tex_rhi_slice_obj is None
    assert w._tex_rhi_key is None


def test_gl_half_res_fbo_cache_attribute_and_preset():
    from mist_weather.render.gl_volume import VolumeRenderWidget

    _qapp()
    w = VolumeRenderWidget()
    assert w._half_fbo is None
    assert w.adaptive_step_budget(interactive=True) <= 64.0
    assert w.render_scale() == pytest.approx(1.0)
    w.set_interactive(True)
    assert w.render_scale() == pytest.approx(0.5)
    w.set_interactive(False)
    assert w.render_scale() == pytest.approx(1.0)
