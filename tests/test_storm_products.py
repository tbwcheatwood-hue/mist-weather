"""Tests for Storm Lab base velocity product and historical archive loading."""
from __future__ import annotations

import gzip
import struct
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from mist_weather.contracts import (
    QUALITY_GATE,
    AppMode,
    Place,
    RadarSite,
    SavedLocation,
)
from mist_weather.radar import archive
from mist_weather.radar import live_nexrad as ln
from mist_weather.radar.colormap import (
    PRODUCT_REFLECTIVITY,
    PRODUCT_VELOCITY,
    colorbar_stops_for_product,
    legend_entries_for_product,
    legend_ticks_for_product,
    product_title_units,
    radar_product,
    velocity_to_rgb,
)
from mist_weather.radar.pack import sample_volume
from mist_weather.render import slice_rgba
from mist_weather.render.fallback import slice_rgba_axis
from mist_weather.state import AppState


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _wait_until(qapp, pred, timeout=6.0):
    end = time.time() + timeout
    while time.time() < end:
        qapp.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    return pred()


# ---------------------------------------------------------------------------
# Synthetic Message 31 builder
# ---------------------------------------------------------------------------
def _data_block(sig: bytes, raw_values: list[int], *, word_size: int = 8,
                scale: float = 2.0, offset: float = 0.0,
                first_gate_m: int = 2125, gate_width_m: int = 5000) -> bytes:
    header = bytearray(28)
    header[0:4] = sig
    header[8:10] = len(raw_values).to_bytes(2, "big")
    header[10:12] = int(first_gate_m).to_bytes(2, "big")
    header[12:14] = int(gate_width_m).to_bytes(2, "big")
    header[19] = word_size
    header[20:24] = struct.pack(">f", scale)
    header[24:28] = struct.pack(">f", offset)
    if word_size == 8:
        data = bytes(int(v) & 0xFF for v in raw_values)
    else:
        data = b"".join(struct.pack(">H", int(v)) for v in raw_values)
    return bytes(header) + data


def _msg31(azimuth: float, elevation: float, block: bytes,
           *, days: int = 0, millis: int = 0) -> bytes:
    offset0 = 16
    block_count = 1
    header_len = 32 + 4 * block_count
    ptr = header_len
    total = offset0 + header_len + len(block)
    if total % 2:
        pad = 1
    else:
        pad = 0
    msg = bytearray(total + pad)
    msg[0:2] = ((total + pad) // 2).to_bytes(2, "big")
    msg[3] = 31
    msg[8:10] = int(days).to_bytes(2, "big")
    msg[10:12] = int(millis).to_bytes(2, "big")
    o = offset0
    msg[o + 12:o + 16] = struct.pack(">f", azimuth)
    msg[o + 18:o + 20] = (2432 // 2).to_bytes(2, "big")
    msg[o + 20] = 1  # 0.25 km radial spacing
    msg[o + 21] = 0
    msg[o + 24:o + 28] = struct.pack(">f", elevation)
    msg[o + 30:o + 32] = block_count.to_bytes(2, "big")
    msg[o + 32:o + 36] = ptr.to_bytes(4, "big")
    msg[o + ptr:o + ptr + len(block)] = block
    return bytes(msg)


def _volume_bytes(block_sig: bytes, raw_values: list[int], *, word_size: int = 8,
                  scale: float = 2.0, offset: float = 0.0) -> bytes:
    msgs: list[bytes] = []
    for elev in (0.5, 1.5):
        for az in (0, 45, 90, 135, 180, 225, 270, 315):
            block = _data_block(block_sig, raw_values, word_size=word_size,
                                scale=scale, offset=offset)
            msgs.append(_msg31(float(az), elev, block))
    return b"".join(msgs)


def _decode(data: bytes, product: str):
    return ln.decode_level2_bytes(
        data, "KTLX", product=product, scan_time=datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc),
        nx=24, ny=24, nz=8, max_range_km=30.0,
    )


def test_dvel_8bit_and_16bit_decoding_and_masking():
    # 8-bit DVEL: raw 0 = below threshold, 1 = range folded, 50 -> (50-128)/2 = -39 m/s,
    # 200 -> (200-128)/2 = +36 m/s.
    data8 = _volume_bytes(b"DVEL", [0, 1, 50, 200, 128], word_size=8, scale=2.0, offset=128.0)
    scan8 = _decode(data8, PRODUCT_VELOCITY)
    assert scan8.scan.product == PRODUCT_VELOCITY
    assert scan8.scan.provenance.units == "m/s"
    assert scan8.frame_id.endswith("-vel")
    values = scan8.volume.dbz[np.isfinite(scan8.volume.dbz)]
    assert values.size > 0
    assert np.all((values >= -39.01) & (values <= 36.01))
    assert np.any(values < -30.0) and np.any(values > 30.0)
    # Raw 0/1 gates are missing; a volume with only those gates has no velocity data.
    with pytest.raises(ln.LiveNexradDecodeError) as masked:
        _decode(_volume_bytes(b"DVEL", [0, 1], word_size=8, scale=2.0, offset=128.0), PRODUCT_VELOCITY)
    assert masked.value.kind == "product_unavailable"

    # 16-bit DVEL: raw 0/1 masked, 240 -> (240-200)/2 = 20, 120 -> -40.
    data16 = _volume_bytes(b"DVEL", [0, 1, 240, 120], word_size=16, scale=2.0, offset=200.0)
    scan16 = _decode(data16, PRODUCT_VELOCITY)
    vals16 = scan16.volume.dbz[np.isfinite(scan16.volume.dbz)]
    assert vals16.size > 0
    assert np.any(np.isclose(vals16, 20.0)) and np.any(np.isclose(vals16, -40.0))
    assert np.all((vals16 >= -40.01) & (vals16 <= 20.01))


def test_velocity_missing_raises_typed_error_and_never_falls_back():
    refl_only = _volume_bytes(b"DREF", [100, 120, 140], word_size=8, scale=2.0, offset=66.0)
    refl = _decode(refl_only, PRODUCT_REFLECTIVITY)
    assert refl.scan.product == PRODUCT_REFLECTIVITY
    assert float(np.nanmax(refl.volume.dbz)) > 15.0
    with pytest.raises(ln.LiveNexradDecodeError) as exc:
        _decode(refl_only, PRODUCT_VELOCITY)
    assert exc.value.kind == "product_unavailable"
    assert "velocity" in str(exc.value).lower()
    with pytest.raises(ln.LiveNexradDecodeError) as exc2:
        ln.decode_level2_bytes(refl_only, "KTLX", product="bogus")
    assert exc2.value.kind == "unsupported_product"
    assert ln.normalize_radar_product("Base Velocity") == PRODUCT_VELOCITY


def test_synthetic_velocity_volume_colormap_and_rendering():
    scan = ln.make_test_volume("KTLX", product=PRODUCT_VELOCITY)
    assert scan.scan.product == PRODUCT_VELOCITY
    assert scan.scan.provenance.units == "m/s"
    assert "synthetic" in scan.detail.lower()
    assert scan.frame_id.endswith("-vel")
    comp = scan.volume.composite_dbz
    finite = comp[np.isfinite(comp)]
    assert finite.size > 0
    assert finite.min() < -10.0 and finite.max() > 10.0
    assert radar_product(scan.volume) == PRODUCT_VELOCITY
    assert product_title_units(PRODUCT_VELOCITY) == ("Base velocity", "m/s")
    assert product_title_units(PRODUCT_REFLECTIVITY) == ("Reflectivity", "dBZ")

    # Velocity colour scale: negative (inbound) is green-dominant, positive is red-dominant.
    rgb = velocity_to_rgb(np.array([-40.0, 0.0, 40.0, np.nan], dtype=np.float32))
    assert rgb.shape == (4, 3)
    assert int(rgb[0, 1]) > int(rgb[0, 0])  # green > red for inbound
    assert int(rgb[2, 0]) > int(rgb[2, 1])  # red > green for outbound
    assert np.all(rgb[3] == 0)              # NaN transparent black

    entries = legend_entries_for_product(PRODUCT_VELOCITY)
    assert [v for v, _ in entries] == list(legend_ticks_for_product(PRODUCT_VELOCITY))
    stops = colorbar_stops_for_product(PRODUCT_VELOCITY)
    assert stops[0][0] < 0 < stops[-1][0]
    assert stops[0][1].startswith("#")

    # Slice RGBA and 2D fallback are product-aware and never fabricate missing space.
    rgba = slice_rgba(scan.volume, 0.5)
    assert rgba.shape[:2] == (scan.volume.nz, scan.volume.nx)
    q = scan.volume.quality[:, int(round(0.5 * (scan.volume.ny - 1))), :]
    assert np.all(rgba[q == 0, 3] == 0)
    assert np.any(rgba[..., 3] > 0)
    rgba2 = slice_rgba_axis(scan.volume, 0.5, axis="lon")
    assert rgba2.shape[0] == scan.volume.nz
    assert np.all(rgba2[scan.volume.quality[:, :, int(round(0.5 * (scan.volume.nx - 1)))] == 0, 3] == 0)

    sample = sample_volume(scan.volume, scan.scan.lat + 0.05, scan.scan.lon + 0.03, 3.0)
    assert sample.quality in {"measured_gate", "estimated_gridding", "outside_coverage"}


def test_archive_listing_filters_sorts_and_rejects_bad_inputs():
    class Resp:
        def __init__(self, status_code, content):
            self.status_code = status_code
            self.content = content

    class Session:
        def __init__(self, responses):
            self.responses = responses
            self.urls = []

        def get(self, url, timeout=None, headers=None):
            self.urls.append(url)
            return self.responses(url)

    def xml(keys: list[str]) -> bytes:
        items = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
        return f"<ListBucketResult>{items}</ListBucketResult>".encode()

    day = date(2026, 6, 18)
    keys = [
        "2026/06/18/KTLX/KTLX20260618_121500_V06",
        "2026/06/18/KTLX/KTLX20260618_120000_V06.gz",
        "2026/06/18/KINX/KINX20260618_120000_V06",          # other station
        "2026/06/17/KTLX/KTLX20260617_235959_V06",          # other day
        "2026/06/18/KTLX/notes.txt",                        # not a V06 key
        "2026/06/18/KTLX/../KTLX20260618_120000_V06",       # traversal
        "2026/06/18/KTLX/KTLX20260618_120000_V06",
    ]
    sess = Session(lambda url: Resp(200, xml(keys)))
    entries = archive.list_archive_volumes("ktlx", day, session=sess)
    assert [e.key for e in entries] == [
        "2026/06/18/KTLX/KTLX20260618_120000_V06",
        "2026/06/18/KTLX/KTLX20260618_120000_V06.gz",
        "2026/06/18/KTLX/KTLX20260618_121500_V06",
    ]
    assert all(e.station_id == "KTLX" and e.url.startswith("https://") for e in entries)
    assert entries[0].label == "2026-06-18 12:00:00 UTC"
    assert "prefix=2026%2F06%2F18%2FKTLX%2F" in sess.urls[0]

    # Empty day is an honest empty list, not fabricated scans.
    assert archive.list_archive_volumes("KTLX", day, session=Session(lambda url: Resp(200, xml([])))) == []
    # HTTP errors, bad XML and bad inputs raise typed errors.
    with pytest.raises(ln.LiveNexradError):
        archive.list_archive_volumes("KTLX", day, session=Session(lambda url: Resp(503, b"")))
    bomb = (b'<!DOCTYPE x [<!ENTITY a "boom">]><ListBucketResult><Contents>'
            b'<Key>2026/06/18/KTLX/KTLX20260618_120000_V06</Key></Contents></ListBucketResult>')
    with pytest.raises(ln.LiveNexradError):
        archive.list_archive_volumes("KTLX", day, session=Session(lambda url: Resp(200, bomb)))
    with pytest.raises(ln.LiveNexradError):
        archive.list_archive_volumes("BAD-ID", day, session=Session(lambda url: Resp(200, xml([]))))
    with pytest.raises(ln.LiveNexradError):
        archive.list_archive_volumes("KTLX", "2026-99-99", session=Session(lambda url: Resp(200, xml([]))))


def test_archive_fetch_decodes_replay_and_bounds_cache(tmp_path):
    class Resp:
        def __init__(self, status_code, content):
            self.status_code = status_code
            self.content = content

    class Session:
        def __init__(self, content, status=200):
            self.content = content
            self.status = status
            self.calls = 0

        def get(self, url, timeout=None, headers=None):
            self.calls += 1
            return Resp(self.status, self.content)

    payload = gzip.compress(_volume_bytes(b"DREF", [100, 120, 140, 0], word_size=8, scale=2.0, offset=66.0))
    key = "2026/06/18/KTLX/KTLX20260618_120000_V06"
    scan = archive.fetch_archive_volume("KTLX", key, cache_dir=tmp_path, session=Session(payload))
    assert scan.is_live is False
    assert scan.scan.is_live is False and scan.scan.mode == "replay"
    assert scan.frame_id.startswith("archive-KTLX-")
    assert scan.source_key == key
    assert scan.station_id == "KTLX"
    assert scan.scan.product == PRODUCT_REFLECTIVITY
    assert scan.scan_time == datetime(2026, 6, 18, 12, 0, tzinfo=timezone.utc)

    # Second fetch for the same key reuses the cache (no extra HTTP call).
    sess = Session(payload)
    scan2 = archive.fetch_archive_volume("KTLX", key, cache_dir=tmp_path, session=sess)
    assert sess.calls == 0 and scan2.frame_id == scan.frame_id

    # Invalid keys, failed downloads and bad payloads are typed errors.
    with pytest.raises(ln.LiveNexradError):
        archive.fetch_archive_volume("KTLX", "not/a/valid/key", cache_dir=tmp_path, session=Session(payload))
    with pytest.raises(ln.LiveNexradError):
        archive.fetch_archive_volume("KTLX", key, cache_dir=tmp_path / "x", session=Session(b"", status=404))
    with pytest.raises(ln.LiveNexradDecodeError):
        bad_key = "2026/06/18/KTLX/KTLX20260618_130000_V06"
        archive.fetch_archive_volume("KTLX", bad_key, cache_dir=tmp_path / "y", session=Session(b"not radar"))

    # Bounded cache keeps only the newest few archive files.
    root = archive.archive_cache_dir(tmp_path) / "KTLX"
    for minute in range(5):
        k = f"2026/06/18/KTLX/KTLX20260618_12{minute:02d}00_V06"
        archive.fetch_archive_volume("KTLX", k, cache_dir=tmp_path, session=Session(payload))
    kept = sorted(p.name for p in root.glob("*_V06*"))
    assert len(kept) == archive.MAX_ARCHIVE_FILES


def _make_live_state(tmp_path, qapp):
    s = AppState(home=tmp_path, offline=True, place_id="moore-ok")
    s.app_mode = AppMode.LIVE
    s.offline = False
    s.place = Place("moore-ok", "Moore", "OK", 35.3395, -97.4867, "America/Chicago")
    s.location_configured = True
    s.radar_sites = [
        RadarSite("KTLX", "Oklahoma City", 35.333, -97.278, 369.0, "OK", 18.6, 80.0),
        RadarSite("KINX", "Tulsa", 36.168, -95.564, 206.0, "OK", 180.0, 62.0),
    ]
    s.saved_locations = [SavedLocation("moore-ok", "Moore", "OK", 35.3395, -97.4867, "America/Chicago")]
    return s


def test_state_archive_load_discards_stale_result(qapp, tmp_path, monkeypatch):
    state = _make_live_state(tmp_path, qapp)
    started = threading.Event()
    release = threading.Event()
    key_slow = "2026/06/18/KTLX/KTLX20260618_120000_V06"
    key_fast = "2026/06/18/KTLX/KTLX20260618_120500_V06"

    def fake_fetch(station, key, *, cache_dir=None, session=None, site=None, **kw):
        if key == key_slow:
            started.set()
            release.wait(5.0)
            scan = ln.make_test_volume(station, scan_time=datetime(2026, 6, 18, 12, 0, tzinfo=timezone.utc), is_live=False)
        else:
            scan = ln.make_test_volume(station, scan_time=datetime(2026, 6, 18, 12, 5, tzinfo=timezone.utc), is_live=False)
        scan.source_key = key
        return scan

    monkeypatch.setattr(archive, "fetch_archive_volume", fake_fetch)
    try:
        state.load_archive_volume("KTLX", key_slow)
        assert _wait_until(qapp, lambda: started.is_set())
        state.load_archive_volume("KTLX", key_fast)
        assert _wait_until(qapp, lambda: state.archive_volume is not None)
        fast = state.archive_volume
        assert fast.source_key == key_fast and fast.is_live is False
        release.set()
        qapp.processEvents()
        time.sleep(0.15)
        qapp.processEvents()
        assert state.archive_volume is fast
        assert state.archive_status != "Not fetched"
        # Clearing or a place change removes the archive volume.
        state.clear_archive_volume()
        assert state.archive_volume is None and state.archive_status == "Not fetched"
    finally:
        release.set()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def test_storm_lab_product_selector_and_inspector(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_NO_3D", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    from mist_weather.ui.storm_lab import ColorbarWidget, StormInspector, StormLabWorkspace

    state = _make_live_state(tmp_path, qapp)
    calls: list[str | None] = []
    monkeypatch.setattr(state, "refresh_radar", lambda product=None: calls.append(product))
    lab = StormLabWorkspace(state)
    lab.show()
    qapp.processEvents()
    try:
        assert lab.product_combo.currentData() == PRODUCT_REFLECTIVITY
        assert [lab.product_combo.itemData(i) for i in range(lab.product_combo.count())] == [
            PRODUCT_REFLECTIVITY, PRODUCT_VELOCITY,
        ]
        now = datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc)
        refl_scan = ln.make_test_volume("KTLX", scan_time=now)
        lab.set_live_volume(refl_scan)
        qapp.processEvents()
        assert lab.live_volume is refl_scan
        assert lab.inspector.product() == PRODUCT_REFLECTIVITY
        lab.set_product(PRODUCT_VELOCITY)
        qapp.processEvents()
        assert lab._product == PRODUCT_VELOCITY and calls == [PRODUCT_VELOCITY]
        assert lab.product_combo.currentData() == PRODUCT_VELOCITY
        assert lab.inspector.product() == PRODUCT_VELOCITY
        assert lab.colorbar.product() == PRODUCT_VELOCITY
        assert not lab.threshold_slider.isEnabled()
        assert "velocity" in lab.threshold_label.text().lower()

        vel_scan = ln.make_test_volume("KTLX", scan_time=now, product=PRODUCT_VELOCITY)
        lab.set_live_volume(vel_scan)
        qapp.processEvents()
        assert "VELOCITY" in lab.mode_pill.text()
        assert "Base velocity" in lab.live_info_label.text() or "velocity" in lab.live_info_label.text().lower()
        assert lab._active_view().volume().scan.product == PRODUCT_VELOCITY
        vol = vel_scan.volume
        # Inspect a measured voxel: inspector reports m/s, not dBZ.
        gate = np.argwhere(np.isfinite(vol.dbz))
        assert len(gate) > 0
        iz, iy, ix = gate[len(gate) // 2]
        from mist_weather.radar.pack import grid_latlon
        lat, lon = grid_latlon(vol, int(iy), int(ix))
        z_km = vol.z_min_km + iz * (vol.z_max_km - vol.z_min_km) / max(1, vol.nz - 1)
        lab._on_point_picked(float(lat), float(lon), float(z_km))
        qapp.processEvents()
        assert "m/s" in lab.inspector.value_label.text() or "No value" in lab.inspector.value_label.text()
        assert "dBZ" not in lab.inspector.value_label.text()
        assert "velocity" in lab.inspector.title_label.text().lower()
        assert "units m/s" in lab.inspector.source_label.text()
        img = lab.grab().toImage()
        assert not img.isNull()
        bar = lab.colorbar.grab().toImage()
        assert not bar.isNull()

        # Bundled historical replay is reflectivity only: velocity selection reverts.
        lab.source_combo.setCurrentIndex(lab.source_combo.findData("replay"))
        qapp.processEvents()
        assert lab.product_combo.currentData() == PRODUCT_REFLECTIVITY
        lab.product_combo.setCurrentIndex(lab.product_combo.findData(PRODUCT_VELOCITY))
        qapp.processEvents()
        assert lab._product == PRODUCT_REFLECTIVITY
        assert lab.product_combo.currentData() == PRODUCT_REFLECTIVITY

        # Standalone inspector and colorbar widgets are product-aware.
        insp = StormInspector()
        insp.set_product(PRODUCT_VELOCITY)
        assert insp.value_label.text() == "— m/s"
        assert "Base velocity" in insp.source_label.text()
        insp.set_product(PRODUCT_REFLECTIVITY)
        assert insp.value_label.text() == "— dBZ"
        cb = ColorbarWidget()
        cb.set_product(PRODUCT_VELOCITY)
        assert cb.product() == PRODUCT_VELOCITY and not cb.grab().toImage().isNull()
    finally:
        lab._closed = True
        lab.close()
        lab.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def test_storm_lab_archive_dialog_and_archived_mode(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_NO_3D", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    from mist_weather.radar.archive import ArchiveVolumeEntry
    from mist_weather.ui.storm_lab import StormLabWorkspace

    state = _make_live_state(tmp_path, qapp)
    monkeypatch.setattr(state, "refresh_radar", lambda product=None: None)
    day = datetime.now(timezone.utc).date() - timedelta(days=2)
    now = datetime(day.year, day.month, day.day, 12, 0, tzinfo=timezone.utc)
    day_path = f"{day:%Y/%m/%d}"
    key_a = f"{day_path}/KTLX/KTLX{day:%Y%m%d}_120000_V06"
    key_b = f"{day_path}/KTLX/KTLX{day:%Y%m%d}_120500_V06"
    entries = [
        ArchiveVolumeEntry(key_a, "https://example.test/a", "KTLX", now),
        ArchiveVolumeEntry(key_b, "https://example.test/b", "KTLX", now.replace(minute=5)),
    ]
    listed: list[tuple] = []

    def fake_list(station, day, **kw):
        listed.append((station, day))
        return entries

    archived_scan = ln.make_test_volume(
        "KTLX", scan_time=now.replace(minute=5), is_live=False,
    )
    archived_scan.source_key = key_b
    fetched: list[tuple] = []

    def fake_fetch(station, key, **kw):
        fetched.append((station, key))
        return archived_scan

    monkeypatch.setattr(archive, "list_archive_volumes", fake_list)
    monkeypatch.setattr(archive, "fetch_archive_volume", fake_fetch)

    lab = StormLabWorkspace(state)
    lab.show()
    qapp.processEvents()
    try:
        dialog = lab.open_archive_dialog()
        assert dialog is lab._archive_dialog
        assert dialog.station_combo.count() >= 2
        assert not dialog.load_btn.isEnabled()
        dialog.set_station("KTLX")
        dialog.set_day(day)
        dialog.find_scans()
        assert _wait_until(qapp, lambda: len(dialog.entries()) == 2)
        assert listed and listed[0][0] == "KTLX" and listed[0][1] == day
        assert dialog.scan_list.count() == 2
        assert dialog.scan_list.currentRow() == 1
        assert dialog.load_btn.isEnabled()
        dialog.load_btn.click()
        qapp.processEvents()
        assert _wait_until(qapp, lambda: lab._archive_mode and lab._archive_volume is archived_scan)
        assert fetched == [("KTLX", key_b)]
        assert "ARCHIVED" in lab.mode_pill.text() and "KTLX" in lab.mode_pill.text()
        assert lab._active_view()._mode_label == "HISTORICAL ARCHIVE"
        assert lab._active_view().volume() is archived_scan.volume
        assert "ARCHIVED" in lab.transport_time_label.text()
        assert not lab.timeline_slider.isEnabled()
        assert not lab.play_btn.isEnabled()
        assert "ARCHIVED" in lab.live_info_label.text()
        assert lab.source_combo.currentData() == "replay"
        assert lab.inspector.product() == PRODUCT_REFLECTIVITY
        # Archive volume can be inspected like replay/live.
        vol = archived_scan.volume
        gate = np.argwhere(np.isfinite(vol.dbz))
        assert len(gate) > 0
        iz, iy, ix = gate[len(gate) // 2]
        from mist_weather.radar.pack import grid_latlon
        lat, lon = grid_latlon(vol, int(iy), int(ix))
        z_km = vol.z_min_km + iz * (vol.z_max_km - vol.z_min_km) / max(1, vol.nz - 1)
        lab._on_point_picked(float(lat), float(lon), float(z_km))
        qapp.processEvents()
        assert "dBZ" in lab.inspector.value_label.text() or "No value" in lab.inspector.value_label.text()
        assert "ARCHIVED" in lab._archive_frame_ref().label

        # Velocity is not offered for archived scans.
        lab.product_combo.setCurrentIndex(lab.product_combo.findData(PRODUCT_VELOCITY))
        qapp.processEvents()
        assert lab.product_combo.currentData() == PRODUCT_REFLECTIVITY
        assert lab._product == PRODUCT_REFLECTIVITY

        # Switching the source exits archive mode back to the live view.
        lab.source_combo.setCurrentIndex(lab.source_combo.findData("live"))
        qapp.processEvents()
        assert lab._archive_mode is False
        assert lab._historical_mode is False
        # Timeline/play return to the bundled replay behaviour.
        lab.source_combo.setCurrentIndex(lab.source_combo.findData("replay"))
        qapp.processEvents()
        assert lab._historical_mode is True
        # Re-choosing the already-highlighted replay entry also exits archive mode.
        lab._apply_archive_volume(archived_scan)
        qapp.processEvents()
        assert lab._archive_mode is True and lab.source_combo.currentData() == "replay"
        lab.source_combo.activated.emit(lab.source_combo.currentIndex())
        qapp.processEvents()
        assert lab._archive_mode is False and lab._historical_mode is True
    finally:
        lab._closed = True
        lab.close()
        lab.deleteLater()
        state._play_timer.stop()
        state._weather_token += 1
        state._ai_token += 1
        qapp.processEvents()


def test_archive_dialog_list_error_is_shown_not_hidden(qapp, monkeypatch):
    from mist_weather.ui.storm_lab import ArchiveDialog

    dialog = ArchiveDialog()
    dialog.show()
    qapp.processEvents()
    try:
        dialog.station_combo.setEditText("BAD")
        dialog.find_scans()
        assert "4-letter" in dialog.status_label.text()
        dialog.set_station("KTLX")
        monkeypatch.setattr(archive, "list_archive_volumes", lambda *a, **k: (_ for _ in ()).throw(ln.LiveNexradError("HTTP 503")))
        dialog.find_scans()
        assert _wait_until(qapp, lambda: "HTTP 503" in dialog.status_label.text())
        assert not dialog.load_btn.isEnabled()
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()
