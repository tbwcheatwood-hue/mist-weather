"""Renderer and fallback tests.

Run headless fallback/unit tests with:
    QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_render.py -q

Run the real OpenGL assertion too (needs a display and working GL 3.3):
    QT_QPA_PLATFORM=xcb DISPLAY=:0 MIST_GL_TEST=1 .venv/bin/python -m pytest tests/test_render.py -q
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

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


# ---- GL teardown / hide-show lifecycle -----------------------------------
@pytest.mark.skipif(os.environ.get("MIST_GL_TEST") != "1", reason="set MIST_GL_TEST=1 with a display to run the real GL check")
def test_real_gl_hide_releases_resources_and_parent_teardown_prints_no_context_warning():
    """Hide must release GPU objects while the context is current, and destroying
    a parent window (or the process) must not print the QOpenGLTexture
    missing-context warning."""
    app = _qapp()
    if app.platformName() != "xcb" and not os.environ.get("DISPLAY"):
        pytest.skip("no display for OpenGL widget")
    from mist_weather.radar.live_nexrad import make_test_volume

    # In-process: hide releases resources, show rebuilds them and renders.
    w = VolumeRenderWidget()
    w.resize(640, 480)
    w.set_volume(make_test_volume().volume)
    w.show()
    _wait(400)
    if w.frame_count == 0:
        w.close()
        pytest.skip("OpenGL 3.3 context unavailable here")
    assert w._gl_ready is True
    w.hide()
    _wait(150)
    assert w._gl_ready is False
    assert w._vol_tex is None and w._slice_tex is None
    before = w.frame_count
    w.show()
    deadline = time.monotonic() + 5.0
    while w.frame_count <= before and time.monotonic() < deadline:
        app.processEvents()
        _wait(20)
    assert w.frame_count > before
    assert w._gl_ready is True and w._vol_tex is not None
    w.close()
    w.deleteLater()
    _wait(50)

    # Subprocess: exit with the volume widget still alive inside a parent
    # window so shutdown destroys the parent and context without closeEvent.
    root = Path(__file__).resolve().parents[1]
    script = (
        "import sys; sys.path.insert(0, %r)\n"
        "from PySide6.QtWidgets import QApplication, QWidget, QVBoxLayout\n"
        "from PySide6.QtCore import QTimer, QEventLoop\n"
        "from mist_weather.render.gl_volume import VolumeRenderWidget\n"
        "from mist_weather.radar.live_nexrad import make_test_volume\n"
        "app = QApplication(['mist-teardown'])\n"
        "top = QWidget(); lay = QVBoxLayout(top)\n"
        "w = VolumeRenderWidget(top); lay.addWidget(w)\n"
        "top.resize(640, 480); w.set_volume(make_test_volume().volume); top.show()\n"
        "loop = QEventLoop(); QTimer.singleShot(600, loop.quit); loop.exec()\n"
        "print('GLRESULT', w.gl_info.get('renderer'), w.frame_count, w._gl_ready, flush=True)\n"
    ) % str(root)
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "xcb"
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr
    assert "GLRESULT" in proc.stdout, proc.stdout + proc.stderr
    assert "destroy() called without a current context" not in proc.stderr, proc.stderr
    assert "Texture has not been destroyed" not in proc.stderr, proc.stderr


# ---- 4K viewport and high-DPR measurements (opt-in) -----------------------
@pytest.mark.skipif(os.environ.get("MIST_GL_TEST") != "1", reason="set MIST_GL_TEST=1 with a display to run the real GL check")
def test_real_gl_4k_viewport_renders_without_window_clamp(tmp_path):
    """Render a true 3840x2160 framebuffer on a 1080p display.

    A normal top-level window is clamped by the window manager to the screen
    size, so the widget is shown with WA_DontShowOnScreen: it still creates a
    real GL context and FBO at the requested size. Measured paint times are
    printed and saved next to the frame; no FPS claim is made.
    """
    app = _qapp()
    if app.platformName() != "xcb" and not os.environ.get("DISPLAY"):
        pytest.skip("no display for OpenGL widget")
    from PySide6.QtCore import Qt
    from mist_weather.radar.live_nexrad import make_test_volume

    w = VolumeRenderWidget()
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.resize(3840, 2160)
    failures: list[str] = []
    paint_ms: list[float] = []
    w.rendererFailed.connect(failures.append)
    w.frameRendered.connect(lambda ms: paint_ms.append(float(ms)))
    w.set_volume(make_test_volume().volume)
    w.show()
    deadline = time.monotonic() + 8.0
    while (w.frame_count < 2 or w.first_frame_ms is None) and time.monotonic() < deadline:
        app.processEvents()
        _wait(20)
    if failures:
        w.close()
        pytest.skip("OpenGL 3.3 context unavailable here: " + failures[0])
    assert w.width() == 3840 and w.height() == 2160
    assert w.devicePixelRatioF() == pytest.approx(1.0)
    assert w.frame_count >= 2, "4K viewport did not paint"
    assert w.gl_info["is_gpu"] is True
    assert w.gl_info["version"]
    img = w.grabFramebuffer()
    assert not img.isNull()
    assert img.width() == 3840 and img.height() == 2160
    img.save(str(tmp_path / "storm_gl_4k.png"))
    colors = set()
    for x in range(160, 3700, 97):
        for y in range(140, 2040, 89):
            colors.add(img.pixel(x, y))
    assert len(colors) > 30
    tele = w.telemetry()
    measured = {
        "logical_size": [w.width(), w.height()],
        "framebuffer": [img.width(), img.height()],
        "device_pixel_ratio": float(w.devicePixelRatioF()),
        "adapter": w.gl_info.get("adapter", ""),
        "gl_version": w.gl_info.get("version", ""),
        "qt_platform": app.platformName(),
        "frames_painted": int(w.frame_count),
        "first_frame_ms": w.first_frame_ms,
        "paint_ms_median_telemetry": tele.get("paint_ms_median"),
        "paint_ms_samples": paint_ms[-10:],
    }
    (tmp_path / "storm_gl_4k_measure.json").write_text(__import__("json").dumps(measured, indent=2))
    print("MIST_4K_RESULT " + __import__("json").dumps(measured))
    w.close()
    w.deleteLater()


@pytest.mark.skipif(os.environ.get("MIST_GL_TEST") != "1", reason="set MIST_GL_TEST=1 with a display to run the real GL check")
def test_real_gl_dpr2_subprocess_renders_4k_framebuffer():
    """With QT_SCALE_FACTOR=2 a 1920x1080 logical widget must allocate a
    3840x2160 framebuffer and paint without errors or teardown warnings."""
    _qapp()
    if not os.environ.get("DISPLAY"):
        pytest.skip("no display for OpenGL widget")
    root = Path(__file__).resolve().parents[1]
    script = (
        "import sys; sys.path.insert(0, %r)\n"
        "from PySide6.QtCore import QEventLoop, QTimer, Qt\n"
        "from PySide6.QtWidgets import QApplication\n"
        "from mist_weather.render.gl_volume import VolumeRenderWidget\n"
        "from mist_weather.radar.live_nexrad import make_test_volume\n"
        "app = QApplication(['mist-dpr2'])\n"
        "def wait(ms):\n"
        "    loop = QEventLoop(); QTimer.singleShot(ms, loop.quit); loop.exec()\n"
        "w = VolumeRenderWidget(); w.setAttribute(Qt.WA_DontShowOnScreen, True)\n"
        "w.resize(1920, 1080)\n"
        "fails = []; w.rendererFailed.connect(fails.append)\n"
        "w.set_volume(make_test_volume().volume); w.show(); wait(900)\n"
        "img = w.grabFramebuffer()\n"
        "import json\n"
        "print('GLRESULT ' + json.dumps({\n"
        "    'logical': [w.width(), w.height()], 'dpr': float(w.devicePixelRatioF()),\n"
        "    'framebuffer': [img.width(), img.height()], 'frames': int(w.frame_count),\n"
        "    'adapter': w.gl_info.get('adapter'), 'paint_ms_median': w.telemetry().get('paint_ms_median'),\n"
        "    'failures': len(fails)}), flush=True)\n"
        "w.close(); w.deleteLater(); wait(50)\n"
    ) % str(root)
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "xcb"
    env["QT_SCALE_FACTOR"] = "2"
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=90, env=env)
    assert proc.returncode == 0, proc.stderr
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("GLRESULT ")), None)
    assert line is not None, proc.stdout + proc.stderr
    import json
    measured = json.loads(line[len("GLRESULT "):])
    print("MIST_DPR2_RESULT " + json.dumps(measured))
    logical_w, logical_h = measured["logical"]
    dpr = float(measured["dpr"])
    fb_w, fb_h = measured["framebuffer"]
    frames = int(measured["frames"])
    paint_median = measured["paint_ms_median"]
    failures = int(measured["failures"])
    assert dpr == pytest.approx(2.0)
    assert (logical_w, logical_h) == (1920, 1080)
    assert (fb_w, fb_h) == (3840, 2160), line
    assert frames >= 1 and failures == 0, line
    assert paint_median >= 0.0
    assert "destroy() called without a current context" not in proc.stderr, proc.stderr
    assert "Texture has not been destroyed" not in proc.stderr, proc.stderr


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


# ---- volumetric lightning, RHI clip-plane, cell cones & control deck ------
def test_gl_shader_declares_raymarch_lightning_and_clip_plane_uniforms():
    from mist_weather.render.gl_volume import FRAGMENT_SHADER, VERTEX_SHADER

    assert "#version 330 core" in FRAGMENT_SHADER and "#version 330 core" in VERTEX_SHADER
    for token in (
        "uVolume", "uSlice", "uSteps", "uDensity", "uExposure", "uBaseRadius",
        "uLightningCount", "uLightningPos[8]", "uLightningIntensity[8]",
        "uShowLightning", "uClipEnabled", "uClipPlane", "uShowBaseplate",
    ):
        assert token in FRAGMENT_SHADER, token
    # Beer-Lambert style front-to-back compositing and hash ray jitter exist.
    assert "trans" in FRAGMENT_SHADER and "hash31" in FRAGMENT_SHADER
    # Presets include the required camera set.
    for key in ("perspective", "north", "west", "vertical", "orbit_lock"):
        assert key in VolumeRenderWidget.PRESETS


def test_gl_widget_lightning_cells_and_rhi_clip_api(volume):
    _qapp()
    from mist_weather.contracts import LightningStrike, StormCellTrack
    from mist_weather.radar.storm_cells import destination_point

    w = VolumeRenderWidget()
    w.resize(800, 520)
    w.set_volume(volume)
    nlat, nlon = destination_point(35.41, -97.44, 120.0, 14.0)
    cell = StormCellTrack(
        cell_id="KTLX-01", centroid_lat=35.41, centroid_lon=-97.44,
        peak_dbz=64.0, echo_top_km=12.5, speed_mph=28.0, heading_deg=120.0,
        track_points=[(nlat, nlon, 15.0)], cone_polygon=[(35.41, -97.44), (nlat, nlon), (35.45, -97.35)],
        eta_minutes=22.0, closest_approach_nm=4.0,
    )
    strike = LightningStrike(strike_id="s1", lat=35.42, lon=-97.45, age_seconds=0.05, is_replay=False)
    w.set_storm_cells([cell])
    w.storm_cells()
    w.set_lightning_strikes([strike])
    w.set_lightning_flashes([(35.42, -97.45, 0.9), (35.44, -97.40, 0.4)])
    assert len(w.lightning_strikes()) == 1
    assert len(w.storm_cells()) == 1
    w.set_show_lightning(False)
    assert w.show_lightning() is False
    w.set_show_cell_cones(False)
    assert w.show_cell_cones() is False
    w.set_show_lightning(True)
    w.set_show_cell_cones(True)
    w.set_rhi_clip(True)
    assert w.rhi_clip() is True
    # Vertical preset enables the hardware RHI cut-plane (snaps offscreen).
    w.preset_view("vertical")
    assert w.rhi_clip() is True and abs(w.camera().pitch_deg - 7.0) < 1e-6
    w.set_rhi_clip(False)
    # Flash collection caps at 8 and survives empty/None inputs.
    w.set_lightning_flashes([(35.4, -97.4, 0.5)] * 12)
    flashes = w._collect_flashes()
    assert len(flashes) == 8
    w.set_lightning_flashes(None)
    w.set_storm_cells(None)
    w.set_lightning_strikes(None)
    assert len(w._collect_flashes()) == 8
    tele = w.telemetry()
    assert tele["cells"] == 0 and tele["lightning"] == 0 and "preset" in tele
    w.set_volume(None)
    w.deleteLater()


def test_fallback_tactical_overlays_render_cells_cones_and_lightning(volume):
    _qapp()
    from mist_weather.contracts import LightningStrike, StormCellTrack
    from mist_weather.radar.storm_cells import StormCellTracker

    w = FallbackSliceWidget()
    w.resize(1100, 700)
    w.set_volume(volume)
    tracker = StormCellTracker("KTLX")
    cells = tracker.update(volume, location=(35.34, -97.49))
    assert cells, "the offline volume has convective cores to track"
    w.set_storm_cells(cells)
    w.set_lightning_strikes([
        LightningStrike("a", 35.41, -97.44, age_seconds=0.1),
        LightningStrike("b", 35.39, -97.50, age_seconds=4.0),
    ])
    w.set_lightning_flashes([(35.41, -97.44, 0.95)])
    assert len(w.storm_cells()) == len(cells)
    assert len(w.lightning_strikes()) == 2
    img_on = w.grab().toImage()
    assert not img_on.isNull()
    colors = set()
    for x in range(80, 1040, 24):
        for y in range(60, 640, 24):
            colors.add(img_on.pixel(x, y))
    assert len(colors) > 30
    # Toggling overlays off changes the tactical chrome but still paints cleanly.
    w.set_show_lightning(False)
    w.set_show_cell_cones(False)
    img_off = w.grab().toImage()
    assert not img_off.isNull()
    assert img_off != img_on
    # RHI cross-section (longitude axis) with RHI cut-plane active.
    w.set_show_lightning(True)
    w.set_show_cell_cones(True)
    w.set_slice_axis("lon")
    w.preset_view("vertical")
    assert w.rhi_clip() is True
    w.set_volume(None)
    assert not w.grab().toImage().isNull()
    w.deleteLater()


def test_colorbar_and_storm_lab_tactical_hooks_controls_transport(volume, tmp_path, monkeypatch):
    _qapp()
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_NOTIFY", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    # This test asserts the software fallback readout; force it even on hosts with GL.
    monkeypatch.setenv("MIST_NO_3D", "1")
    from mist_weather.contracts import LightningStrike, StormCellTrack
    from mist_weather.providers.places import SAMPLE_PLACE
    from mist_weather.radar.storm_cells import StormCellTracker
    from mist_weather.state import AppState
    from mist_weather.ui.storm_lab import ColorbarWidget, StormLabWorkspace

    bar = ColorbarWidget()
    bar.resize(400, 26)
    bar.set_threshold(35.0)
    assert not bar.grab().toImage().isNull()
    bar.deleteLater()

    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    lab = StormLabWorkspace(state)
    lab.resize(1320, 900)
    lab.show()
    _wait(80)
    try:
        # Deck controls and colourbar.
        assert lab.threshold_slider.minimum() == 15 and lab.threshold_slider.maximum() == 75
        lab.threshold_slider.setValue(35)
        assert lab.threshold_dbz == 35.0 and lab.threshold_label.text() == "35 dBZ"
        assert lab.colorbar._threshold == 35.0
        assert "RENDERER:" in lab.renderer_label.text()
        assert "SOFTWARE FALLBACK" in lab.renderer_label.text()
        for key in ("perspective", "north", "west", "vertical", "orbit_lock"):
            assert key in lab.camera_buttons
        lab.camera_buttons["north"].click()
        assert lab.camera_buttons["north"].property("active") == "true"
        lab.camera_buttons["vertical"].click()
        assert lab.fallback_widget.rhi_clip() is True
        lab.camera_buttons["perspective"].click()

        # Tactical overlay hooks feed both viewport widgets.
        cells = StormCellTracker("KTLX").update(volume, location=SAMPLE_PLACE.lat)
        cells = StormCellTracker("KTLX").update(volume, location=(SAMPLE_PLACE.lat, SAMPLE_PLACE.lon))
        lab.set_storm_cells(cells)
        assert lab.storm_cells() == cells and lab.fallback_widget.storm_cells() == cells
        strikes = [LightningStrike("x1", 35.41, -97.44, age_seconds=0.05)]
        lab.set_lightning_strikes(strikes)
        assert lab.fallback_widget.lightning_strikes() == strikes
        lab.set_lightning_flashes([(35.41, -97.44, 0.9)])
        assert lab.fallback_widget._lightning_flashes
        lab.lightning_chip.setChecked(False)
        assert lab.fallback_widget.show_lightning() is False
        lab.lightning_chip.setChecked(True)
        lab.cones_chip.setChecked(False)
        assert lab.fallback_widget.show_cell_cones() is False
        lab.cones_chip.setChecked(True)

        # Renderer readout for the workstation footer.
        lab.set_frame_rate(60.4)
        assert lab.renderer_mode() == "software_fallback"
        assert lab.renderer_text() == "SOFTWARE FALLBACK (60.4 FPS)"
        lab.set_frame_rate(None)

        # Transport: scrubber drives the shared cursor and enters replay.
        current_widget = lab._active_view()
        lab.source_combo.setCurrentIndex(lab.source_combo.findData("replay"))
        _wait(40)
        n_frames = len(state.cursor.frames)
        assert lab.timeline_slider.maximum() == max(0, n_frames - 1)
        assert lab.timeline_slider.isEnabled() and lab.play_btn.isEnabled()
        lab.timeline_slider.setValue(2)
        _wait(40)
        assert state.cursor.index == 2
        assert lab._historical_mode is True
        assert lab.transport_time_label.text()
        # Speed buttons retime the shared play timer.
        base = state._play_timer.interval()
        lab.speed_buttons[2.0].click()
        assert state._play_timer.interval() < base
        lab.speed_buttons[1.0].click()
        assert "2D FALLBACK" in lab.render_pill.text()
        img = lab.grab().toImage()
        assert not img.isNull() and img.width() == 1320
        # Missing frame (gap) clears cells without raising.
        gap_idx = next((i for i, f in enumerate(state.cursor.frames) if f.missing), None)
        if gap_idx is not None:
            lab.timeline_slider.setValue(gap_idx)
            _wait(40)
            assert lab.fallback_widget.storm_cells() == []
    finally:
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        lab.close()
        lab.deleteLater()
