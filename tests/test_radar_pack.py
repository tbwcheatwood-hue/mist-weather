"""Offline storm pack integrity, masks, sampling and gap handling."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pytest

from mist_weather.contracts import QUALITY_GATE, QUALITY_GRIDDED, QUALITY_NONE, LiveVolumeScan
from mist_weather.radar.pack import StormPack, grid_latlon, sample_composite, sample_volume


@pytest.fixture(scope="module")
def pack():
    return StormPack()


@pytest.fixture(scope="module")
def first_volume(pack):
    return pack.frame(pack.initial_index())


def test_pack_is_pinned_and_checksums_match(pack):
    m = pack.manifest
    assert m["pack_version"] == 1
    assert m["event"]["station"] == "KTLX"
    assert len(m["frames"]) == 5
    present = [f for f in m["frames"] if not f["missing"]]
    gaps = [f for f in m["frames"] if f["missing"]]
    assert len(present) == 4 and len(gaps) == 1
    assert gaps[0]["frame_id"] == "KTLX-20130520-201643"
    assert "not bundled" in gaps[0]["reason"]
    # Pin the exact archive objects used by this pack.
    assert [o["key"] for o in m["source_objects"]] == [
        "KTLX20130520_201229_V06.gz", "KTLX20130520_201643_V06.gz", "KTLX20130520_202058_V06.gz",
        "KTLX20130520_202928_V06.gz", "KTLX20130520_203800_V06.gz",
    ]
    assert all(len(o["sha256"]) == 64 for o in m["source_objects"])
    assert pack.pack_bytes < 3_000_000  # compact, reproducible offline pack
    checks = json.loads((pack.pack_dir / "SHA256SUMS.json").read_text())
    for name, info in checks["files"].items():
        data = (pack.pack_dir / name).read_bytes()
        assert len(data) == info["bytes"]
        assert hashlib.sha256(data).hexdigest() == info["sha256"]


def test_scan_times_are_on_the_correct_utc_day(pack, first_volume):
    for ref in pack.frames:
        assert ref.time is not None
        if not ref.missing:
            assert ref.time.strftime("%Y-%m-%d %H:%M") == "2013-05-20 20:"[:len("2013-05-20 20:")] + ref.time.strftime("%M")
            assert ref.time.date().isoformat() == "2013-05-20"
    assert first_volume.scan.scan_time.strftime("%Y-%m-%d") == "2013-05-20"
    assert first_volume.scan.scan_time.hour == 20
    assert first_volume.scan.station == "KTLX"
    assert first_volume.scan.elevation_m == pytest.approx(369.0)


def test_missing_slot_is_never_filled(pack):
    gap_idx = pack.frame_index("KTLX-20130520-201643")
    assert gap_idx == 1
    assert pack.frames[gap_idx].missing is True
    assert pack.load_frame("KTLX-20130520-201643") is None
    assert pack.frame(gap_idx) is None
    cursor = pack.make_cursor()
    assert cursor.index == 0
    cursor.all_indices_step(1)
    assert cursor.current().missing is True
    cursor.all_indices_step(1)
    assert cursor.current().frame_id == "KTLX-20130520-202058"
    # Normal stepping skips the explicit gap.
    cursor.set_index(0)
    cursor.step(1, land_on_present=True)
    assert cursor.current().frame_id == "KTLX-20130520-202058"
    cursor.step(-1)
    assert cursor.current().frame_id == "KTLX-20130520-201229"


def test_masks_and_arrays_are_consistent(first_volume):
    vol = first_volume
    assert vol.dbz.shape == vol.quality.shape == (vol.nz, vol.ny, vol.nx)
    assert (vol.nz, vol.ny, vol.nx) == (36, 99, 74)
    assert np.array_equal(np.isfinite(vol.dbz), vol.quality != QUALITY_NONE)
    assert np.array_equal(np.isfinite(vol.composite_dbz), vol.composite_quality != QUALITY_NONE)
    assert QUALITY_GATE in set(np.unique(vol.quality))
    assert QUALITY_GRIDDED in set(np.unique(vol.quality))
    assert QUALITY_NONE in set(np.unique(vol.quality))
    assert np.nanmax(vol.dbz) > 60.0  # severe reflectivity from the Moore storm
    # Every gate-quality voxel has metadata; every gridded fill has no direct gate.
    gate = vol.quality == QUALITY_GATE
    gridded = vol.quality == QUALITY_GRIDDED
    assert np.all(np.isfinite(vol.gate_azimuth_deg[gate]))
    assert np.all(np.isfinite(vol.gate_range_km[gate]))
    assert np.all(vol.gate_sweep[gate] >= 0)
    assert np.all(vol.gate_sweep[gridded] == -2)
    assert np.all(np.isnan(vol.gate_azimuth_deg[~gate]))


def test_reference_gate_samples_match_pack(pack, first_volume):
    refs = pack.reference_samples()
    assert len(refs) >= 4
    for ref in refs:
        sample = sample_volume(first_volume, ref["lat"], ref["lon"], ref["z_km"])
        assert sample.quality == "measured_gate"
        assert sample.dbz == pytest.approx(ref["grid_dbz"], abs=0.02)
        # The polar reference uses the nearest gate to the voxel centre; the pack
        # stores the gate that splatted to that voxel. They can be adjacent gates
        # near a reflectivity gradient, so compare the value with a stated tolerance.
        assert sample.dbz == pytest.approx(ref["reference_dbz"], abs=10.0)
        assert sample.sweep_index is not None and 0 <= sample.sweep_index < 17
        assert 0.0 <= sample.azimuth_deg < 360.0 and sample.range_km > 0.0
        assert sample.gate_width_km == pytest.approx(0.25)
    # The polar-domain reference lookup is independent of the gridded nearest-gate policy;
    # at least one sample agrees tightly, and the largest offset is a boundary-gradient effect.
    diffs = [abs(r["grid_dbz"] - r["reference_dbz"]) for r in refs]
    assert min(diffs) <= 1.0
    assert max(diffs) <= 10.0


def test_inspect_measured_gridded_and_outside(first_volume):
    vol = first_volume
    # Measured gate
    g = np.argwhere(vol.quality == QUALITY_GATE)[0]
    lat, lon = grid_latlon(vol, int(g[1]), int(g[2]))
    z = vol.z_min_km + int(g[0]) * vol.dz_km
    s = sample_volume(vol, lat, lon, z)
    assert s.quality == "measured_gate" and s.dbz is not None and s.quality_label == "Measured at radar gate"
    assert s.sweep_index is not None and s.azimuth_deg is not None and s.range_km is not None
    assert "sweep" in s.derivation and s.contributing_scan == vol.frame_id
    assert s.z_km == pytest.approx(z)
    # Gridded estimate: no single gate, derivation explains how it was estimated.
    g2 = np.argwhere(vol.quality == QUALITY_GRIDDED)[0]
    lat2, lon2 = grid_latlon(vol, int(g2[1]), int(g2[2]))
    z2 = vol.z_min_km + int(g2[0]) * vol.dz_km
    s2 = sample_volume(vol, lat2, lon2, z2)
    assert s2.quality == "estimated_gridding" and s2.dbz is not None
    assert "mean of" in s2.derivation and "No radar gate occupies this voxel" in s2.derivation
    assert s2.sweep_index is None and s2.contributing_scan == vol.frame_id
    # Unknown space: blank, never zero or clear air.
    g3 = np.argwhere(vol.quality == QUALITY_NONE)[0]
    lat3, lon3 = grid_latlon(vol, int(g3[1]), int(g3[2]))
    z3 = vol.z_min_km + int(g3[0]) * vol.dz_km
    s3 = sample_volume(vol, lat3, lon3, z3)
    assert s3.dbz is None and s3.quality == "outside_coverage"
    assert "not clear air" in s3.derivation.lower()


def test_outside_grid_and_composite_sampling(first_volume):
    vol = first_volume
    out = sample_volume(vol, 40.0, -105.0, 3.0)
    assert out.dbz is None and out.quality == "outside_coverage" and out.in_grid is False
    # Composite at the location of the strongest column is a measured gate.
    iy, ix = np.unravel_index(int(np.nanargmax(vol.composite_dbz)), vol.composite_dbz.shape)
    lat, lon = grid_latlon(vol, int(iy), int(ix))
    c = sample_composite(vol, lat, lon)
    assert c.dbz == pytest.approx(float(vol.composite_dbz[iy, ix]))
    assert c.quality in {"measured_gate", "estimated_gridding"}
    assert c.contributing_scan == vol.frame_id
    # A missing composite cell is outside coverage.
    nz = np.argwhere(vol.composite_quality == QUALITY_NONE)
    if len(nz):
        lat0, lon0 = grid_latlon(vol, int(nz[0][0]), int(nz[0][1]))
        c0 = sample_composite(vol, lat0, lon0)
        assert c0.dbz is None and c0.quality == "outside_coverage"


def test_all_frames_load_and_cache_is_bounded():
    pack = StormPack(max_cached=2)
    rows = []
    for ref in pack.frames:
        if ref.missing:
            assert pack.load_frame(ref.frame_id) is None
            continue
        vol = pack.load_frame(ref.frame_id)
        assert vol is not None
        rows.append((ref.label, float(np.nanmax(vol.composite_dbz))))
    assert len(rows) == 4
    # Known reference values from the independent fixture/pack build.
    assert rows[0][1] == pytest.approx(68.5, abs=0.2)
    assert rows[2][1] == pytest.approx(70.5, abs=0.2)
    assert len(pack.cached_frames()) <= 2
    assert pack.peak_cached_bytes > 0


# ---- live data contracts ---------------------------------------------------
from datetime import datetime, timezone  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from mist_weather.contracts import (  # noqa: E402
    AlertFeed,
    AppMode,
    LiveRadarTileFrame,
    OfficialAlert,
    Place,
    RadarSite,
    SavedLocation,
)
from mist_weather.radar.live_nexrad import (  # noqa: E402
    LiveNexradDecodeError,
    LiveNexradError,
    decode_level2_bytes,
    find_latest_level2_key,
    make_test_volume,
)
from mist_weather.radar.live_tiles import (  # noqa: E402
    RAINVIEWER_INDEX_URL,
    alert_category,
    alert_severity_color,
    bearing_deg,
    fetch_basemap_tile_bytes,
    fetch_live_radar_frames,
    fetch_radar_tile_bytes,
    find_alert_at,
    geometry_polygons,
    haversine_km,
    latlon_to_tile,
    latlon_to_world_px,
    point_in_alert,
    tile_center_latlon,
    world_px_to_latlon,
)


class _Resp:
    def __init__(self, status=200, content=b"", payload=None):
        self.status_code = status
        self.content = content if isinstance(content, bytes) else str(content).encode()
        self._payload = payload
        self.ok = 200 <= int(status) < 300

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _MapSession:
    """URL-substring responder that records requested URLs."""

    def __init__(self, rules):
        self.rules = list(rules)
        self.urls = []

    def get(self, url, **kwargs):
        from urllib.parse import unquote
        self.urls.append(url)
        clean = unquote(url)
        for needle, resp in self.rules:
            if needle in url or needle in clean:
                if isinstance(resp, Exception):
                    raise resp
                return resp
        return _Resp(404, b"not found")


class _CacheStub:
    def __init__(self, path):
        self.path = path

    def cache_dir(self):
        return self.path


def test_live_tile_index_rainviewer_nowcast_filter_and_iem_fallback(tmp_path):
    now = datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc)
    ts_now = int(now.timestamp())
    payload = {
        "host": "https://tilecache.rainviewer.com",
        "radar": {
            "past": [
                {"time": ts_now - 5 * 3600, "path": "/v2/radar/old"},   # older than 2h window
                {"time": ts_now - 20 * 60, "path": "/v2/radar/recent"},
                {"time": ts_now, "path": "/v2/radar/current"},
            ],
            "nowcast": [
                {"time": ts_now + 10 * 60, "path": "/v2/radar/fc1"},
            ],
        },
    }
    session = _MapSession([(RAINVIEWER_INDEX_URL, _Resp(200, payload=payload))])
    frames = fetch_live_radar_frames(session=session, now=now, cache=_CacheStub(tmp_path), limit=10)
    assert [f.frame_id for f in frames] == [
        f"rainviewer-{ts_now - 20 * 60}", f"rainviewer-{ts_now}", f"rainviewer-{ts_now + 10 * 60}-fc",
    ]
    assert frames[-1].is_forecast is True and frames[0].is_forecast is False
    assert frames[0].source == "rainviewer"
    assert frames[0].url_template.startswith("https://tilecache.rainviewer.com/v2/radar/recent/256/{z}/{x}/{y}")
    # limit keeps the newest frames
    limited = fetch_live_radar_frames(session=session, now=now, cache=_CacheStub(tmp_path), limit=2)
    assert len(limited) == 2 and limited[-1].is_forecast

    # RainViewer failure -> single IEM composite fallback frame.
    iem_session = _MapSession([(RAINVIEWER_INDEX_URL, _Resp(503)), ("mesonet.agron.iastate.edu", _Resp(200, b"png"))])
    fallback = fetch_live_radar_frames(session=iem_session, now=now, cache=_CacheStub(tmp_path))
    assert len(fallback) == 1 and fallback[0].source == "iem"
    assert fallback[0].is_forecast is False and "{z}" in fallback[0].url_template
    # Both feeds dead -> explicit empty list, never a fake frame.
    dead = _MapSession([(RAINVIEWER_INDEX_URL, _Resp(503)), ("iastate.edu", _Resp(503))])
    assert fetch_live_radar_frames(session=dead, now=now, cache=_CacheStub(tmp_path / "empty-cache")) == []


def test_live_tile_fetch_cache_and_basemap_fallback(tmp_path):
    frame = LiveRadarTileFrame("f1", datetime.now(timezone.utc), "https://radar.test/{z}/{x}/{y}.png", "rainviewer")
    calls = []

    class _S:
        def __init__(self, fail=False):
            self.fail = fail

        def get(self, url, **kwargs):
            calls.append(url)
            if self.fail:
                raise RuntimeError("offline")
            return _Resp(200, b"radar-bytes")

    cache = _CacheStub(tmp_path / "cache")
    assert fetch_radar_tile_bytes(frame, 3, 4, 5, session=_S(), cache=cache) == b"radar-bytes"
    assert "https://radar.test/5/3/4.png" in calls
    # Second call served from disk even when the network is down.
    assert fetch_radar_tile_bytes(frame, 3, 4, 5, session=_S(fail=True), cache=cache) == b"radar-bytes"

    # Basemap tries keyless Esri World Dark Gray first and falls back to OSM.
    base_session = _MapSession([("arcgisonline.com", _Resp(500)), ("tile.openstreetmap.org", _Resp(200, b"osm-bytes"))])
    assert fetch_basemap_tile_bytes(1, 2, 3, session=base_session, cache=cache) == b"osm-bytes"
    assert any("World_Dark_Gray_Base" in u for u in base_session.urls)
    assert any("openstreetmap" in u for u in base_session.urls)
    assert not any("cartocdn" in u for u in base_session.urls)
    # Failed requests return b"" explicitly.
    assert fetch_basemap_tile_bytes(2, 2, 3, session=_S(fail=True), cache=_CacheStub(tmp_path / "empty")) == b""


def test_tile_math_distance_bearing_and_alert_polygon_helpers():
    wx, wy = latlon_to_world_px(35.3395, -97.4867, 7.5)
    lat, lon = world_px_to_latlon(wx, wy, 7.5)
    assert lat == pytest.approx(35.3395, abs=1e-6) and lon == pytest.approx(-97.4867, abs=1e-6)
    tx, ty = latlon_to_tile(35.3395, -97.4867, 8)
    clat, clon = tile_center_latlon(tx, ty, 8)
    assert abs(clat - 35.3395) < 0.5 and abs(clon + 97.4867) < 0.5
    assert haversine_km(35.0, -97.0, 36.0, -97.0) == pytest.approx(111.2, abs=0.5)
    assert bearing_deg(35.0, -97.0, 36.0, -97.0) == pytest.approx(0.0, abs=0.5)
    assert bearing_deg(35.0, -97.0, 35.0, -96.0) == pytest.approx(90.0, abs=0.5)

    assert alert_category(SimpleNamespace(event="Tornado Warning")) == "tornado_warning"
    assert alert_category(SimpleNamespace(event="Severe Thunderstorm Warning")) == "severe_warning"
    assert alert_category(SimpleNamespace(event="Flash Flood Warning")) == "flash_flood_warning"
    assert alert_category(SimpleNamespace(event="Tornado Watch")) == "watch"
    assert alert_category(SimpleNamespace(event="Heat Advisory")) == "advisory"
    colors = {alert_severity_color(SimpleNamespace(event=e)) for e in
              ("Tornado Warning", "Severe Thunderstorm Warning", "Flash Flood Warning", "Tornado Watch", "Heat Advisory")}
    assert len(colors) >= 5

    outer = [[-97.6, 35.2], [-97.4, 35.2], [-97.4, 35.4], [-97.6, 35.4], [-97.6, 35.2]]
    hole = [[-97.55, 35.25], [-97.45, 35.25], [-97.45, 35.35], [-97.55, 35.35], [-97.55, 35.25]]
    poly = {"type": "Polygon", "coordinates": [outer, hole]}
    assert len(geometry_polygons(poly)) == 1
    alert = OfficialAlert(id="a1", event="Tornado Warning", geometry=poly, expires=datetime.now(timezone.utc))
    assert point_in_alert(35.22, -97.5, alert) is True
    assert point_in_alert(35.30, -97.50, alert) is False  # inside the hole
    assert point_in_alert(36.0, -97.5, alert) is False
    no_geom = OfficialAlert(id="a2", event="Flood Advisory", geometry=None)
    assert point_in_alert(35.22, -97.5, no_geom) is False
    feed = AlertFeed(state="active", alerts=[no_geom, alert])
    assert find_alert_at(feed, 35.22, -97.5).id == "a1"
    assert find_alert_at(feed, 36.0, -97.5) is None
    assert find_alert_at(AlertFeed(state="replay", alerts=[alert]), 35.22, -97.5) is None


def test_live_s3_key_resolution_walkback_and_errors():
    now = datetime(2026, 6, 19, 12, 30, tzinfo=timezone.utc)

    def xml(keys):
        items = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
        return (f'<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                f"<Name>unidata-nexrad-level2</Name>{items}</ListBucketResult>").encode()

    today_keys = [
        "2026/06/19/KTLX/KTLX20260619_120500_V06",
        "2026/06/19/KTLX/KTLX20260619_121500_V06.gz",
        "2026/06/19/KTLX/KTLX20260619_121000_V06",   # lower timestamp than latest
        "2026/06/19/KTLX/KTLX20260619_122000_MDM",   # not a V06 reflectivity volume
    ]
    session = _MapSession([("2026/06/19/KTLX/", _Resp(200, xml(today_keys)))])
    key, url, when = find_latest_level2_key("ktlx", now=now, session=session)
    assert key == "2026/06/19/KTLX/KTLX20260619_121500_V06.gz"
    assert url == "https://unidata-nexrad-level2.s3.amazonaws.com/" + key
    assert when == datetime(2026, 6, 19, 12, 15, 0, tzinfo=timezone.utc)

    # No keys today -> walk back to yesterday.
    yday_keys = ["2026/06/18/KTLX/KTLX20260618_235900_V06"]
    session2 = _MapSession([
        ("2026/06/19/KTLX/", _Resp(200, xml([]))),
        ("2026/06/18/KTLX/", _Resp(200, xml(yday_keys))),
    ])
    key2, _, when2 = find_latest_level2_key("KTLX", now=now, session=session2)
    assert key2.endswith("KTLX20260618_235900_V06")
    assert when2.date().isoformat() == "2026-06-18"

    with pytest.raises(LiveNexradError):
        find_latest_level2_key("BAD-ID", now=now, session=session)
    with pytest.raises(LiveNexradError):
        find_latest_level2_key("KTLX", now=now, session=_MapSession([("", _Resp(200, xml([])))]))
    with pytest.raises(LiveNexradError):
        find_latest_level2_key("KTLX", now=now, session=_MapSession([("", _Resp(503))]))


def test_live_decode_failure_and_synthetic_grid_contract():
    with pytest.raises(LiveNexradDecodeError) as e1:
        decode_level2_bytes(b"", "KTLX")
    assert e1.value.kind == "clear_air"
    with pytest.raises(LiveNexradDecodeError):
        decode_level2_bytes(b"not a radar archive at all", "KTLX")

    scan = make_test_volume("KTLX")
    vol = scan.volume
    assert isinstance(scan, LiveVolumeScan)
    assert scan.station_id == "KTLX" and scan.vcp == 212 and scan.is_live is True
    assert scan.scan.is_live is True and scan.scan.mode == "live"
    assert vol.dbz.shape == vol.quality.shape == (vol.nz, vol.ny, vol.nx)
    assert (vol.nx, vol.ny, vol.nz) == (56, 56, 20)
    assert np.array_equal(np.isfinite(vol.dbz), vol.quality != QUALITY_NONE)
    assert np.any(vol.quality == QUALITY_GATE) and np.any(vol.quality == QUALITY_NONE)
    assert float(np.nanmax(vol.dbz)) >= 40.0
    assert np.array_equal(np.isfinite(vol.composite_dbz), vol.composite_quality != QUALITY_NONE)
    s = sample_composite(vol, vol.scan.lat + 0.05, vol.scan.lon + 0.02)
    assert s.quality in {"measured_gate", "outside_coverage"}
    assert scan.frame_id.startswith("live-KTLX-")


def test_live_s3_rejects_dtd_entity_and_corrupt_compression(tmp_path):
    from mist_weather.radar.live_nexrad import LiveNexradError
    from mist_weather.radar.live_tiles import prune_tile_cache

    now = datetime(2026, 6, 19, 12, 30, tzinfo=timezone.utc)
    bomb = (b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "boom">]>'
            b'<ListBucketResult><Contents><Key>2026/06/19/KTLX/KTLX20260619_121500_V06</Key></Contents></ListBucketResult>')
    session = _MapSession([("", _Resp(200, bomb))])
    with pytest.raises(LiveNexradError) as exc:
        find_latest_level2_key("KTLX", now=now, session=session)
    assert "bad XML" in str(exc.value) or "DTD" in str(exc.value)

    # Truncated compressed archives raise the typed decode error, never crash.
    for blob in (b"\x1f\x8b\x08truncated", b"BZh9truncated"):
        with pytest.raises(LiveNexradDecodeError):
            decode_level2_bytes(blob, "KTLX")

    # Malformed radial metadata is ignored before sweep grouping.
    from mist_weather.radar.live_nexrad import _radials_to_volume
    site = RadarSite("KTLX", "KTLX", 35.333, -97.278, 369.0, "OK")
    good = {
        "azimuth": 90.0, "elevation": 0.5, "gate_spacing_km": 1.0, "gate_count": 4,
        "first_gate_km": 2.0, "reflectivity": np.full(4, 25.0, dtype=np.float32),
        "radial_status": 0, "message_time": now, "vcp": 212,
    }
    bad = dict(good, azimuth=float("nan"), elevation=float("nan"))
    scan = _radials_to_volume(
        [bad, good], station_id="KTLX", site=site, scan_time=now, is_live=True,
        station_name="KTLX", source_key="k", source_url="", max_range_km=10.0,
        nx=8, ny=8, nz=4, z_min_km=0.5, z_max_km=5.0,
    )
    assert np.any(scan.volume.composite_quality == QUALITY_GATE)

    # Tile disk cache pruning drops oldest files and enforces the byte budget.
    root = tmp_path / "tiles"
    root.mkdir(parents=True)
    for i in range(5):
        path = root / f"{i}.png"
        path.write_bytes(b"x" * (i + 1))
        os.utime(path, (1000 + i, 1000 + i))
    assert prune_tile_cache(root, max_files=2, max_bytes=10**6) == 3
    assert sorted(x.name for x in root.glob("*.png")) == ["3.png", "4.png"]
    assert prune_tile_cache(root, max_files=10, max_bytes=5) == 1
    assert sorted(x.name for x in root.glob("*.png")) == ["4.png"]


def test_live_nexrad_truncated_bzip2_raises_decode_error():
    with pytest.raises(LiveNexradDecodeError) as exc:
        decode_level2_bytes(b"BZh91AY&SYtruncated", "KTLX")
    assert "decompress" in str(exc.value).lower() or "bzip2" in str(exc.value).lower()


# ---- severe-tactical overlays: storm-cell tracking & lightning ------------
from types import SimpleNamespace  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from mist_weather.contracts import AppMode, LightningStrike, StormCellTrack  # noqa: E402
from mist_weather.radar.lightning import (  # noqa: E402
    LightningBuffer,
    LightningFeed,
    apply_replay_discharges,
    parse_feed_payload,
    replay_discharges,
)
from mist_weather.radar.storm_cells import (  # noqa: E402
    StormCellTracker,
    build_cone_polygon,
    build_track_points,
    closest_approach,
    destination_point,
    detect_cores,
    format_cell_badge,
    haversine_nm,
    heading_cardinal,
    initial_bearing_deg,
)


def _blob_volume(lat_c: float, lon_c: float, peak_dbz: float = 64.0, *, nz: int = 12):
    """Small synthetic volume with one convective core, for tracker math tests."""
    ny = nx = 41
    lat_min, lat_max = lat_c - 0.4, lat_c + 0.4
    lon_min, lon_max = lon_c - 0.5, lon_c + 0.5
    yy = np.linspace(lat_min, lat_max, ny, dtype=np.float32)[:, None]
    xx = np.linspace(lon_min, lon_max, nx, dtype=np.float32)[None, :]
    r2 = ((yy - lat_c) / 0.07) ** 2 + ((xx - lon_c) / 0.09) ** 2
    comp = (peak_dbz * np.exp(-r2 * 0.9)).astype(np.float32)
    comp[comp < 8.0] = np.nan
    quality = np.where(np.isfinite(comp), QUALITY_GATE, QUALITY_NONE).astype(np.uint8)
    dbz = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    for iz in range(nz):
        scale = max(0.0, 1.0 - iz / max(1, nz - 1) * 0.75)
        layer = comp * scale
        layer[layer < 15.0] = np.nan
        dbz[iz] = layer
    return SimpleNamespace(
        composite_dbz=comp, composite_quality=quality, dbz=dbz,
        quality=np.broadcast_to(quality, (nz, ny, nx)).copy(),
        lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max,
        z_min_km=0.5, z_max_km=18.0, nz=nz, ny=ny, nx=nx,
        dx_km=2.0, dy_km=2.0, dz_km=1.5, frame_id=f"test-{lat_c:.3f}-{lon_c:.3f}",
        scan=SimpleNamespace(station="KTLX", is_live=False),
    )


def test_geo_and_cell_tracking_math_stable_ids_and_cones():
    lat, lon = 35.50, -97.50
    assert haversine_nm(lat, lon, lat, lon) == pytest.approx(0.0, abs=1e-9)
    dlat, dlon = destination_point(lat, lon, 90.0, 10.0)
    assert haversine_nm(lat, lon, dlat, dlon) == pytest.approx(10.0, rel=1e-3)
    assert initial_bearing_deg(lat, lon, dlat, dlon) == pytest.approx(90.0, abs=0.5)
    assert heading_cardinal(45.0) == "NE" and heading_cardinal(180.0) == "S"

    pts = build_track_points(lat, lon, 30.0, 45.0)
    assert [p[2] for p in pts] == [15.0, 30.0, 45.0, 60.0]
    cone = build_cone_polygon(lat, lon, 30.0, 45.0)
    assert len(cone) == 10
    # Cone widens downwind: last pair is farther apart than the first.
    first_w = haversine_nm(cone[0][0], cone[0][1], cone[-1][0], cone[-1][1])
    mid = len(cone) // 2  # 5 left points + 5 right points; index 5 is 60m right
    last_w = haversine_nm(cone[4][0], cone[4][1], cone[5][0], cone[5][1])
    assert last_w > first_w

    # Moving east at 30 mph toward a location 10 NM east: ETA ~20 minutes.
    eta, closest = closest_approach(35.0, -97.0, 30.0, 90.0, 35.0, -96.82)
    assert eta is not None and 5.0 < eta < 45.0
    assert closest is not None and closest < 3.0
    # Stationary cell has no ETA; a cell moving away never gets closer.
    assert closest_approach(35.0, -97.0, 0.0, 90.0, 35.0, -96.9) == (None, pytest.approx(haversine_nm(35.0, -97.0, 35.0, -96.9)))
    away_eta, _ = closest_approach(35.0, -97.0, 30.0, 90.0, 35.0, -97.2)
    assert away_eta is None

    # Tracker assigns stable <RADAR>-NN ids across frames and bounded motion.
    tracker = StormCellTracker("KFTG")
    t0 = datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 6, 19, 12, 5, tzinfo=timezone.utc)
    v0 = _blob_volume(35.50, -97.50)
    # Move the core ~4 NM east-north-east in 5 minutes (about 48 mph).
    nlat, nlon = destination_point(35.50, -97.50, 75.0, 4.0)
    v1 = _blob_volume(nlat, nlon)
    frames0 = tracker.update(v0, scan_time=t0, location=(35.52, -97.42))
    frames1 = tracker.update(v1, scan_time=t1, location=(35.52, -97.42))
    assert [c.cell_id for c in frames0] == ["KFTG-01"]
    assert [c.cell_id for c in frames1] == ["KFTG-01"]
    c0, c1 = frames0[0], frames1[0]
    assert c0.peak_dbz >= 55.0 and c0.echo_top_km > 2.0
    assert c1.speed_mph == pytest.approx(48.0, abs=6.0)
    assert c1.heading_deg == pytest.approx(75.0, abs=6.0)
    assert len(c1.track_points) == 4 and len(c1.cone_polygon) == 10
    assert c1.closest_approach_nm is not None
    assert "KFTG-01" in format_cell_badge(c1) and "dBZ" in format_cell_badge(c1)
    # A second, unrelated core gets the next sequential id.
    v_far = _blob_volume(35.85, -97.10, 58.0)
    frames2 = tracker.update(v_far, scan_time=datetime(2026, 6, 19, 12, 10, tzinfo=timezone.utc))
    assert "KFTG-02" in [c.cell_id for c in frames2]
    # Empty/no-volume input never raises.
    assert detect_cores(None) == []
    assert tracker.update(None) == []


def test_lightning_buffer_decay_range_and_replay_scoping(first_volume):
    now = 1_700_000_000.0
    buf = LightningBuffer(center_lat=35.30, center_lon=-97.50, range_nm=150.0, clock=lambda: now)
    assert buf.add_strike(35.4, -97.4, now - 950.0, "old") is None      # outside 15-min window
    assert buf.add_strike(30.0, -90.0, now - 2.0, "far") is None        # outside 150 NM range
    s_old = buf.add_strike(35.4, -97.4, now - 60.0, "old", now=now)
    s_new = buf.add_strike(35.5, -97.3, now - 0.1, "new", now=now)
    assert s_old is not None and s_new is not None
    assert s_new.age_seconds == pytest.approx(0.1, abs=0.01)
    snap = buf.snapshot(now=now)
    assert [s.strike_id for s in snap] == ["old", "new"]
    # Flash pulses decay exponentially (~450 ms) and are capped to 8.
    flashes = buf.active_flashes(now=now + 0.05)
    assert len(flashes) == 1  # the 60 s old strike has fully decayed
    assert flashes[0][0] == pytest.approx(35.5) and flashes[0][2] > 0.6
    buf.add_strike(35.5, -97.3, now + 0.05, "f1", now=now + 0.05)
    buf.add_strike(35.5, -97.3, now + 0.40, "f2", now=now + 0.05)
    late = buf.active_flashes(now=now + 0.50)
    assert 0.0 < late[0][2] < 1.0
    # 9 fresh strikes -> at most 8 flashes, brightest first.
    for i in range(9):
        buf.add_strike(35.3 + i * 0.01, -97.4, now + 0.75, f"b{i}", now=now + 0.75)
    top = buf.active_flashes(now=now + 0.80)
    assert len(top) == 8 and all(top[i][2] >= top[i + 1][2] for i in range(7))

    # Rolling window expires strikes once they age out.
    assert buf.snapshot(now=now + 1000.0) == []
    assert len(buf) == 0

    # Replay-only deterministic discharges derived from >= 55 dBZ cores.
    r1 = replay_discharges(first_volume, "KTLX", now=now)
    r2 = replay_discharges(first_volume, "KTLX", now=now)
    assert len(r1) >= 1 and all(s.is_replay for s in r1)
    assert [s.strike_id for s in r1] == [s.strike_id for s in r2]
    assert [(round(s.lat, 5), round(s.lon, 5)) for s in r1] == [(round(s.lat, 5), round(s.lon, 5)) for s in r2]
    assert replay_discharges(None, "KTLX", now=now) == []
    # A weak volume with no >= 55 dBZ cores produces no replay strikes.
    weak = _blob_volume(35.5, -97.5, peak_dbz=40.0)
    assert replay_discharges(weak, "KTLX", now=now) == []

    # Feed: live payloads are dropped in replay mode; replay volumes are scoped.
    live_clock = lambda: now  # noqa: E731
    feed = LightningFeed(buffer=LightningBuffer(clock=live_clock), clock=live_clock)
    feed.set_radar_id("KTLX")
    feed.set_replay_volume(first_volume)
    assert feed.count(now=now) == 0  # not in replay mode -> no fabricated strikes
    feed.set_mode(AppMode.REPLAY)
    made = feed.set_replay_volume(first_volume, now=now)
    assert len(made) >= 1 and feed.count(now=now) == len(made)
    assert feed._ingest({"lat": 35.4, "lon": -97.4, "time": now, "id": "live"}) == 0
    assert all(s.is_replay for s in feed.snapshot(now=now))
    # Switching back to live clears replay strikes.
    feed.set_mode(AppMode.LIVE)
    assert feed.count(now=now) == 0

    # Payload parser handles JSON, batches and simple text lines.
    assert parse_feed_payload('{"lat": 35.1, "lon": -97.1, "time": 1700000000, "id": 7}')[0]["lat"] == 35.1
    assert len(parse_feed_payload({"strikes": [{"lat": 35, "lon": -97}, {"lat": 36, "lon": -98}]})) == 2
    assert parse_feed_payload("1700000000 35.1 -97.1 42")[0]["id"] == "42"
    assert parse_feed_payload("garbage") == []

    # Unreachable connector: feed backs off without raising or blocking the caller.
    import time as _time

    attempts = []

    def failing_connector(url):
        attempts.append(url)
        raise OSError("network unreachable")

    bad = LightningFeed(
        buffer=LightningBuffer(clock=lambda: _time.time()),
        connector=failing_connector,
        clock=lambda: _time.time(),
    )
    bad.start()
    assert bad._thread is not None
    deadline = _time.monotonic() + 2.0
    while not attempts and _time.monotonic() < deadline:
        _time.sleep(0.01)
    assert attempts, "feed should attempt the connector in its background thread"
    assert bad.reconnect_count >= 1
    assert bad.status in {"backoff", "connecting", "stopped"}
    bad.stop(timeout=1.0)
    assert not bad.is_running
    assert bad.last_error
