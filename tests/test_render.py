"""Renderer and fallback tests.

Run headless fallback/unit tests with:
    QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_render.py -q

Run the real OpenGL assertion too (needs a display and working GL 3.3):
    QT_QPA_PLATFORM=xcb DISPLAY=:0 MIST_GL_TEST=1 .venv/bin/python -m pytest tests/test_render.py -q
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from mist_weather.contracts import QUALITY_GATE, QUALITY_GRIDDED, QUALITY_NONE
from mist_weather.radar.pack import StormPack, sample_volume
from mist_weather.render import (
    clamp_slice_fraction,
    data_fracs_to_latlonz,
    slice_index,
    slice_latitude,
    slice_rgba,
    world_to_data_fracs,
)
from mist_weather.render.fallback import FallbackSliceWidget
from mist_weather.render.gl_volume import VolumeRenderWidget


@pytest.fixture(scope="module")
def pack():
    return StormPack(max_cached=2)


@pytest.fixture(scope="module")
def volume(pack):
    vol = pack.load_frame("KTLX-20130520-202058")
    assert vol is not None
    return vol


def _qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(["mist-render-test"])
    return app


def _wait(ms: int) -> None:
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


# ---- pure geometry / pack invariants --------------------------------------
def test_pack_volume_shape_and_quality_mask(volume):
    assert volume.dbz.shape == (36, 99, 74)
    assert volume.quality.shape == volume.dbz.shape
    assert volume.dbz.dtype == np.float32
    assert volume.quality.dtype == np.uint8
    assert np.array_equal(np.isfinite(volume.dbz), volume.quality != QUALITY_NONE)
    # All three classes exist: measured gate, gridded estimate, unknown space.
    assert np.any(volume.quality == QUALITY_GATE)
    assert np.any(volume.quality == QUALITY_GRIDDED)
    assert np.any(volume.quality == QUALITY_NONE)
    assert np.array_equal(np.isfinite(volume.composite_dbz), volume.composite_quality != QUALITY_NONE)
    assert float(np.nanmax(volume.dbz)) > 55.0


def test_missing_slot_is_explicit_and_not_filled(pack):
    idx = pack.frame_index("KTLX-20130520-201643")
    assert idx == 1
    ref = pack.frames[idx]
    assert ref.missing is True
    assert "not bundled" in ref.reason.lower() or "no observation" in ref.reason.lower()
    assert pack.frame(idx) is None
    assert pack.load_frame(ref.frame_id) is None


def test_reference_samples_match_pack(pack, volume):
    refs = pack.reference_samples()
    assert len(refs) >= 3
    for ref in refs:
        if ref["frame_id"] != volume.frame_id:
            continue
        s = sample_volume(volume, ref["lat"], ref["lon"], ref["z_km"])
        assert s.quality == "measured_gate"
        assert abs(float(s.dbz) - ref["grid_dbz"]) < 0.05
        # The polar second pass differs only by nearest-gate vs grid rounding.
        assert abs(ref["grid_dbz"] - ref["reference_dbz"]) <= 10.5


def test_slice_fraction_clamped_and_maps_to_latitude(volume):
    assert clamp_slice_fraction(-2) == 0.0
    assert clamp_slice_fraction(3) == 1.0
    assert clamp_slice_fraction(float("nan")) == 0.5
    assert clamp_slice_fraction("0.25") == 0.25
    assert slice_index(volume, 0.0) == 0
    assert slice_index(volume, 1.0) == volume.ny - 1
    assert slice_latitude(volume, 0.5) == pytest.approx((volume.lat_min + volume.lat_max) / 2)
    lat, lon, z = data_fracs_to_latlonz(volume, 0.25, 0.5, 0.7)
    x, y, zz = world_to_data_fracs(volume, lat, lon, z)
    assert (x, y, zz) == pytest.approx((0.25, 0.5, 0.7))


def test_slice_rgba_shape_alpha_and_unknown_space(volume):
    frac = (35.3395 - volume.lat_min) / (volume.lat_max - volume.lat_min)
    rgba = slice_rgba(volume, frac)
    assert rgba.shape == (volume.nz, volume.nx, 4)
    assert rgba.dtype == np.uint8
    iy = slice_index(volume, frac)
    empty = volume.quality[:, iy, :] == QUALITY_NONE
    assert np.any(empty) and np.all(rgba[empty, 3] == 0)
    assert np.any(rgba[..., 3] > 180)
    cine = slice_rgba(volume, frac, cinematic=True)
    # The illustrative look changes colour only; coverage alpha stays identical.
    assert np.array_equal(cine[..., 3], rgba[..., 3])
    # Texture upload orientation used by the GL widget: [north, up, east, rgba].
    from mist_weather.radar.colormap import dbz_to_rgba_volume

    tex = np.transpose(dbz_to_rgba_volume(volume.dbz, volume.quality), (1, 0, 2, 3))
    assert tex.shape == (volume.ny, volume.nz, volume.nx, 4)
    assert np.all(tex[volume.quality.transpose(1, 0, 2) == QUALITY_NONE, 3] == 0)


# ---- QPainter fallback ----------------------------------------------------
def test_fallback_widget_renders_and_picks(volume, tmp_path):
    _qapp()
    w = FallbackSliceWidget()
    w.resize(1000, 640)
    w.set_volume(volume)
    w.set_slice_fraction(0.5)
    w.set_selected_point(35.3395, -97.4867, 3.0)
    picked = []
    w.pointPicked.connect(lambda a, b, c: picked.append((a, b, c)))
    # Shared API surface.
    for name in ("set_volume", "set_slice_fraction", "set_cinematic", "preset_view", "reset_view", "set_selected_point"):
        assert callable(getattr(w, name))
    p = w.pick_at(500, 320)
    assert p is not None
    lat, lon, z = p
    assert volume.lat_min <= lat <= volume.lat_max
    assert volume.lon_min <= lon <= volume.lon_max
    assert volume.z_min_km <= z <= volume.z_max_km
    # Out-of-slice clicks do not pick.
    assert w.pick_at(2, 2) is None
    img = w.grab().toImage()
    assert not img.isNull()
    assert img.width() == 1000 and img.height() == 640
    # The rendered image is not a flat fill.
    colors = set()
    for x in range(100, 900, 25):
        for y in range(80, 560, 25):
            colors.add(img.pixel(x, y))
    assert len(colors) > 25
    w.set_cinematic(True)
    w.set_slice_fraction(0.42)
    w.preset_view("overhead")
    img2 = w.grab().toImage()
    assert not img2.isNull()
    # Missing volume clears the slice without raising.
    w.set_volume(None)
    img3 = w.grab().toImage()
    assert not img3.isNull()
    w.deleteLater()


def test_fallback_slice_fraction_clamped(volume):
    _qapp()
    w = FallbackSliceWidget()
    w.resize(900, 600)
    w.set_volume(volume)
    w.set_slice_fraction(-5.0)
    assert w.slice_fraction() == 0.0
    w.set_slice_fraction(9.0)
    assert w.slice_fraction() == 1.0
    w.deleteLater()


def test_gl_resource_cleanup_releases_program_vao_and_textures():
    _qapp()

    class _FakeGL:
        def __init__(self):
            self.released = 0
            self.destroyed = 0
            self.deleted = 0

        def release(self):
            self.released += 1

        def destroy(self):
            self.destroyed += 1

        def deleteLater(self):
            self.deleted += 1

    w = VolumeRenderWidget()
    program, vao, vol_tex, slice_tex = _FakeGL(), _FakeGL(), _FakeGL(), _FakeGL()
    w._program = program
    w._vao = vao
    w._vol_tex = vol_tex
    w._slice_tex = slice_tex
    w._uniform_locs = {"uVolume": 0}
    w._gl_ready = True
    w._destroy_gl_resources()
    assert program.released == 1 and program.deleted == 1
    assert vao.released == 1 and vao.deleted == 1
    assert vol_tex.destroyed == 1 and slice_tex.destroyed == 1
    assert w._program is None and w._vao is None
    assert w._vol_tex is None and w._slice_tex is None
    assert w._uniform_locs == {} and w._gl_ready is False
    # Calling cleanup twice is safe (closeEvent after an explicit release).
    w._destroy_gl_resources()
    w.deleteLater()


# ---- real OpenGL widget (opt-in) ------------------------------------------
@pytest.mark.skipif(os.environ.get("MIST_GL_TEST") != "1", reason="set MIST_GL_TEST=1 with a display to run the real GL check")
def test_real_gl_widget_renders_volume_and_picks(volume, tmp_path):
    app = _qapp()
    if app.platformName() != "xcb" and not os.environ.get("DISPLAY"):
        pytest.skip("no display for OpenGL widget")
    w = VolumeRenderWidget()
    w.resize(1280, 760)
    failures = []
    frames = []
    w.rendererFailed.connect(failures.append)
    w.frameRendered.connect(frames.append)
    w.show()
    _wait(250)
    if failures:
        pytest.skip("OpenGL 3.3 context unavailable here: " + failures[0])
    # The widget may already have painted blank frames before a volume exists.
    prior_frames = len(frames)
    w.set_volume(volume)
    deadline = time.monotonic() + 5.0
    while (len(frames) <= prior_frames or w.first_frame_ms is None) and time.monotonic() < deadline:
        app.processEvents()
        _wait(20)
    assert not failures
    assert len(frames) > prior_frames, "the GL widget never reported a painted frame after set_volume"
    assert w.first_frame_ms is not None and w.first_frame_ms >= 0.0
    assert w.gl_info["is_gpu"] is True
    assert "NVIDIA" in w.gl_info["renderer"] or w.gl_info["adapter"]
    assert w.gl_info["version"]
    img = w.grabFramebuffer()
    assert not img.isNull() and img.width() == 1280 and img.height() == 760
    img.save(str(tmp_path / "storm_gl_data.png"))
    # Count distinct colours and make sure the frame is not a blank clear.
    colors = set()
    for x in range(80, 1200, 23):
        for y in range(60, 700, 21):
            colors.add(img.pixel(x, y))
    assert len(colors) > 60
    # A ray through the centre must hit the slice plane inside the data grid.
    picked = w.pick_data_point(w.width() / 2, w.height() / 2)
    assert picked is not None
    lat, lon, z = picked
    assert volume.lat_min <= lat <= volume.lat_max
    assert volume.lon_min <= lon <= volume.lon_max
    assert volume.z_min_km <= z <= volume.z_max_km
    # Changing the slice moves the picked latitude to that plane.
    w.set_slice_fraction(0.25)
    picked2 = w.pick_data_point(w.width() / 2, w.height() / 2)
    assert picked2 is not None
    expected_lat = volume.lat_min + 0.25 * (volume.lat_max - volume.lat_min)
    assert picked2[0] == pytest.approx(expected_lat, abs=1e-6)
    # Presets, cinematic mode and missing volume repaint without GL errors.
    for preset in ("overhead", "side", "orbit"):
        w.preset_view(preset)
        app.processEvents()
        _wait(30)
    w.set_cinematic(True)
    w.set_selected_point(35.3395, -97.4867, 3.0)
    w.set_slice_fraction(0.42)
    app.processEvents()
    _wait(80)
    w.grabFramebuffer().save(str(tmp_path / "storm_gl_cinematic.png"))
    assert not failures
    w.set_volume(None)
    app.processEvents()
    _wait(80)
    blank = w.grabFramebuffer()
    assert not blank.isNull()
    assert not failures
    # Missing frame never re-uses the previous texture.
    assert w.volume() is None
    w.close()
    w.deleteLater()


# ---- live radar renderer controls -----------------------------------------
def test_fallback_threshold_slice_axis_elevation_and_telemetry(volume):
    _qapp()
    from mist_weather.render.fallback import slice_rgba_axis
    from mist_weather.contracts import QUALITY_NONE

    w = FallbackSliceWidget()
    w.resize(960, 640)
    w.set_volume(volume)
    w.set_slice_fraction(0.5)
    # Default axis is the historical latitude cut.
    assert w.slice_axis() == "lat"
    lat0 = volume.lat_min + 0.5 * (volume.lat_max - volume.lat_min)
    picked_lat = w.pick_at(480, 300)
    assert picked_lat is not None and picked_lat[0] == pytest.approx(lat0, abs=1e-6)

    # Longitude cut (RHI-style north-south plane) changes picking coordinates.
    w.set_slice_axis("lon")
    assert w.slice_axis() == "lon"
    picked_lon = w.pick_at(480, 300)
    assert picked_lon is not None
    assert picked_lon[1] == pytest.approx(volume.lon_min + 0.5 * (volume.lon_max - volume.lon_min), abs=1e-6)
    assert volume.lat_min <= picked_lon[0] <= volume.lat_max
    assert volume.z_min_km <= picked_lon[2] <= volume.z_max_km
    img_axis = w.grab().toImage()
    assert not img_axis.isNull()

    # dBZ threshold masks weak echoes in the slice texture.
    low = slice_rgba_axis(volume, 0.5, axis="lon")
    masked = slice_rgba_axis(volume, 0.5, axis="lon", threshold_dbz=30.0)
    ix = int(round(0.5 * (volume.nx - 1)))
    below = np.isfinite(volume.dbz[:, :, ix]) & (volume.dbz[:, :, ix] < 30.0)
    if np.any(below):
        assert np.all(masked[below, 3] == 0)
        assert np.count_nonzero(masked[..., 3]) < np.count_nonzero(low[..., 3])
    w.set_threshold_dbz(30.0)
    assert w.threshold_dbz() == 30.0
    img_masked = w.grab().toImage()
    assert not img_masked.isNull()

    # Elevation lock and mode label are wired and paint safely.
    w.set_elevation_km(4.0)
    assert w.elevation_km() == 4.0
    w.set_mode_label("LIVE NEXRAD")
    w.set_cinematic(True)
    img_live = w.grab().toImage()
    assert not img_live.isNull()
    tele = w.telemetry()
    assert tele["fallback"] is True and tele["is_gpu"] is False
    assert "QPainter" in tele["renderer"]
    assert tele["fps"] >= 0.0 and tele["paint_ms_median"] >= 0.0
    for name in ("set_slice_axis", "set_threshold_dbz", "set_elevation_km", "set_mode_label", "telemetry"):
        assert callable(getattr(w, name))
    w.set_volume(None)
    assert not w.grab().toImage().isNull()
    w.deleteLater()


def test_live_volume_contract_renders_in_fallback():
    _qapp()
    from mist_weather.radar.live_nexrad import make_test_volume

    scan = make_test_volume("KTLX", is_live=True)
    w = FallbackSliceWidget()
    w.resize(900, 600)
    w.set_volume(scan.volume)
    w.set_mode_label("LIVE NEXRAD")
    w.set_threshold_dbz(10.0)
    img = w.grab().toImage()
    assert not img.isNull()
    assert w.volume() is scan.volume
    assert w.pick_at(450, 300) is not None
    w.deleteLater()


def test_gl_widget_live_control_api_without_context(volume):
    _qapp()
    w = VolumeRenderWidget()
    w.resize(800, 520)
    w.set_volume(volume)
    w.set_threshold_dbz(20.0)
    assert w.threshold_dbz() == 20.0
    w.set_slice_fraction(0.5)
    w.set_slice_axis("lon")
    assert w.slice_axis() == "lon"
    picked = w.pick_data_point(400, 260)
    assert picked is not None
    assert picked[1] == pytest.approx(volume.lon_min + 0.5 * (volume.lon_max - volume.lon_min), abs=1e-6)
    w.set_elevation_km(4.0)
    assert w.elevation_km() == 4.0
    w.set_mode_label("LIVE NEXRAD")
    tele = w.telemetry()
    assert tele["fallback"] is False
    assert "fps" in tele and "paint_ms_median" in tele
    assert tele["slice_axis"] == "lon" and tele["threshold_dbz"] == 20.0
    w.set_volume(None)
    w.deleteLater()
