"""Audit regression tests for providers, live feeds and cache integrity."""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from mist_weather.providers import cache as cache_mod
from mist_weather.providers import nws as nws_mod
from mist_weather.providers import open_meteo, spc
from mist_weather.providers.cache import MistCache, prune_cache_dir
from mist_weather.radar import lightning, live_nexrad, live_tiles, satellite

NOW = datetime(2026, 6, 19, 12, 7, tzinfo=timezone.utc)


class Resp:
    def __init__(self, status=200, content=b"", payload=None, headers=None):
        self.status_code = status
        self.content = content if isinstance(content, bytes) else str(content).encode()
        self._payload = payload
        self.headers = headers or {}
        self.ok = 200 <= int(status) < 300
        self.closed = False

    def json(self):
        return self._payload

    def close(self):
        self.closed = True


class Session:
    def __init__(self, rules):
        self.rules = list(rules)
        self.urls = []
        self.responses = []

    def get(self, url, **kwargs):
        from urllib.parse import unquote

        self.urls.append(url)
        clean = unquote(url)
        for needle, resp in self.rules:
            if callable(needle):
                if not needle(url):
                    continue
            elif needle not in url and needle not in clean:
                continue
            if isinstance(resp, Exception):
                raise resp
            if isinstance(resp, list):
                resp = resp.pop(0)
            self.responses.append(resp)
            return resp
        return Resp(404, b"nope")


# ---------------------------------------------------------------------------
# NWS / Open-Meteo / SPC null and schema resilience
# ---------------------------------------------------------------------------
def test_nws_observation_null_madis_fields_stay_none():
    payload = {
        "properties": {
            "timestamp": "2026-06-19T11:53:00+00:00",
            "textDescription": "Fair",
            "temperature": {"value": None, "unitCode": "wmoUnit:degC"},
            "windSpeed": {"value": None, "unitCode": "wmoUnit:km_h-1"},
            "windGust": {"value": None, "unitCode": "wmoUnit:km_h-1"},
            "dewpoint": {"value": None, "unitCode": "wmoUnit:degC"},
            "relativeHumidity": {"value": None},
            "barometricPressure": {"value": None, "unitCode": "wmoUnit:Pa"},
            "visibility": {"value": None, "unitCode": "wmoUnit:m"},
            "heatIndex": {"value": None, "unitCode": "wmoUnit:degC"},
            "windChill": {"value": None, "unitCode": "wmoUnit:degC"},
        }
    }
    obs = nws_mod.parse_observation(payload, "KXYZ", "Test")
    assert obs.temperature_f is None
    assert obs.wind_speed_mph is None and obs.wind_gust_mph is None
    assert obs.dewpoint_f is None and obs.humidity_percent is None
    assert obs.pressure_inhg is None and obs.visibility_mi is None
    # Missing values must never become zero.
    assert all(v != 0 for v in (obs.temperature_f, obs.wind_speed_mph, obs.pressure_inhg))


def test_nws_rejects_nan_and_malformed_shapes():
    assert nws_mod._num(float("nan")) is None
    assert nws_mod._num(float("inf")) is None
    assert nws_mod._num("NaN") is None
    with pytest.raises(nws_mod.FeedError):
        nws_mod.parse_hourly([])
    with pytest.raises(nws_mod.FeedError):
        nws_mod.parse_daily({"properties": None})
    with pytest.raises(nws_mod.FeedError):
        nws_mod.parse_observation([], "KXYZ", "Test")
    # Non-string timestamps are skipped, not crashed on.
    assert nws_mod.parse_hourly({"properties": {"periods": [{"startTime": 12345, "temperature": 70}]}}) == []
    # Null period values stay None.
    periods = nws_mod.parse_hourly({"properties": {"periods": [{
        "startTime": "2026-06-19T12:00:00+00:00", "endTime": "2026-06-19T13:00:00+00:00",
        "temperature": None, "temperatureUnit": "F",
        "probabilityOfPrecipitation": {"value": None},
        "windSpeed": None, "windGust": None, "dewpoint": {"value": None},
        "relativeHumidity": {"value": None},
    }]}})
    assert len(periods) == 1
    assert periods[0].temperature_f is None and periods[0].pop_percent is None
    assert periods[0].wind_speed_mph is None


def test_nws_request_closes_responses_on_retry_and_success(tmp_path):
    first = Resp(429, b"slow", headers={"Retry-After": "0.01"})
    second = Resp(200, payload={"ok": True})
    session = Session([("example.test", [first, second])])
    provider = nws_mod.NWSProvider(cache=MistCache(tmp_path / "mist.db"), session=session, max_retries=1, retry_delay=0.0, sleep_fn=lambda _s: None)
    assert provider._request_json("https://example.test/x") == {"ok": True}
    assert first.closed is True and second.closed is True


def test_open_meteo_num_rejects_non_finite():
    assert open_meteo._num(float("nan")) is None
    assert open_meteo._num(float("-inf")) is None
    assert open_meteo._num("Infinity") is None
    assert open_meteo._num("12.5") == 12.5
    assert open_meteo._num(None) is None


def test_spc_ignores_non_finite_rings_and_handles_bad_inputs():
    feature = {
        "type": "Feature",
        "properties": {"LABEL": "SLGT", "DN": 3},
        "geometry": {"type": "Polygon", "coordinates": [[
            [-100.0, 35.0], [float("nan"), 36.0], [-99.0, 35.0], [-100.0, 35.0],
        ]]},
    }
    assert spc.parse_spc_geojson({"type": "FeatureCollection", "features": [feature]}) == []
    good = {
        "type": "Feature",
        "properties": {"LABEL": "SLGT", "DN": 3},
        "geometry": {"type": "Polygon", "coordinates": [[
            [-100.0, 35.0], [-99.0, 35.0], [-99.0, 36.0], [-100.0, 35.0],
        ]]},
    }
    # Bad day value must not crash.
    parsed = spc.parse_spc_geojson({"features": [good]}, day="bad")
    assert parsed and parsed[0].day == 1
    assert spc.parse_spc_geojson("not json") == []
    assert spc.parse_spc_geojson({"features": "nope"}) == []
    # Malformed CSV rows are skipped without raising.
    rows = spc.parse_lsr_csv("Lat,Lon\n35,-97\n\x00bad", kind="hail")
    assert len(rows) == 1 and rows[0].lat == 35.0 and rows[0].lon == -97.0
    ok_csv = "Time,F_Scale,Location,County,State,Lat,Lon,Comments\n12:00,UNK,Test,County,OK,,,bad\n"
    assert spc.parse_lsr_csv(ok_csv, kind="torn") == []


# ---------------------------------------------------------------------------
# Cache eviction and LRU semantics
# ---------------------------------------------------------------------------
def test_prune_cache_dir_evicts_least_recently_accessed(tmp_path):
    root = tmp_path / "lru"
    root.mkdir()
    files = []
    for i in range(4):
        f = root / f"f{i}.bin"
        f.write_bytes(b"x" * 10)
        files.append(f)
    base = time.time() - 500
    # Same mtime for all, different access times: f1 is least recently used.
    for i, f in enumerate(files):
        atime = base - 100 if i == 1 else base + i
        import os

        os.utime(f, (atime, base))
    removed = prune_cache_dir(root, max_files=2, max_bytes=1024)
    assert removed == 2
    assert not files[1].exists()
    assert files[3].exists()


def test_cached_get_closes_retry_responses(tmp_path):
    first = Resp(503, b"down")
    second = Resp(200, b"ok", headers={"ETag": '"v1"'})
    session = Session([("example.test", [first, second])])
    cache = MistCache(tmp_path / "mist.db")
    res = cache.cached_get("k", "https://example.test/a", ttl=60, session=session, now=NOW,
                           policy=cache_mod.SourcePolicy(ttl=60, max_retries=1), sleeper=lambda _s: None)
    assert res.status == 200 and res.body == b"ok"
    assert first.closed is True and second.closed is True


# ---------------------------------------------------------------------------
# Live radar: chunk rollover, dedupe, GRIB2 offsets, IEM probe fallback
# ---------------------------------------------------------------------------
class _Radial:
    pass


def test_chunk_assembler_dedupes_radials_and_rolls_over(monkeypatch):
    def fake_parse(data, product="reflectivity"):
        text = data.decode()
        if text.startswith("S"):
            return [
                {"azimuth": float(a), "elevation": 0.5, "gate_spacing_km": 1.0, "gate_count": 4,
                 "reflectivity": np.full(4, 35.0, dtype=np.float32), "message_time": NOW}
                for a in range(0, 180, 5)
            ]
        if text == "I":
            return [
                {"azimuth": float(a), "elevation": 1.5, "gate_spacing_km": 1.0, "gate_count": 4,
                 "reflectivity": np.full(4, 45.0, dtype=np.float32), "message_time": NOW}
                for a in range(0, 40, 5)
            ]
        return []

    monkeypatch.setattr(live_nexrad, "_parse_radials", fake_parse)
    asm = live_nexrad.LiveChunkAssembler("KFFC")
    key_s = "202606/19/KFFC/KFFC20260619_120500_S"
    key_i = "202606/19/KFFC/KFFC20260619_120500_I0"
    assert asm.ingest(key_s, b"S") is True
    assert asm.ingest(key_s, b"S") is False  # duplicate chunk key skipped
    n = len(asm.radials)
    # Different key containing the same radials must not duplicate them.
    assert asm.ingest("202606/19/KFFC/KFFC20260619_120500_I9", b"S") is True
    assert len(asm.radials) == n
    asm.ingest(key_i, b"I")
    assert asm.state.sweeps_received == 2
    # Rollover: a newer S chunk resets the volume instead of mixing radials.
    newer_s = "202606/19/KFFC/KFFC20260619_121000_S"
    assert asm.ingest(newer_s, b"S") is True
    assert asm.state.scan_time == datetime(2026, 6, 19, 12, 10, tzinfo=timezone.utc)
    assert asm.state.sweeps_received == 1 and asm.state.complete is False
    # Late S from the older scan is ignored once the newer scan has radials.
    assert asm.ingest("202606/19/KFFC/KFFC20260619_120500_S2", b"S") is False
    # Out-of-order assemble dedupes identical keys and orders S/I/E.
    vol = live_nexrad.assemble_chunk_bytes(
        "KFFC", [(key_i, b"I"), (key_s, b"S"), (key_s, b"S")],
        scan_time=NOW, nx=16, ny=16, nz=6, max_range_km=50.0,
    )
    assert vol.station_id == "KFFC"


def test_grib2_simple_decoder_section_offsets():
    def section(num, body):
        return (len(body) + 5).to_bytes(4, "big") + bytes([num]) + body

    sec3 = bytearray(33)
    sec3[7:9] = (0).to_bytes(2, "big")          # grid template 3.0
    sec3[25:29] = (2).to_bytes(4, "big")         # Ni
    sec3[29:33] = (1).to_bytes(4, "big")         # Nj
    import struct

    sec5 = bytearray(15)
    sec5[0:4] = (2).to_bytes(4, "big")           # number of points
    sec5[4:6] = (0).to_bytes(2, "big")           # template 5.0
    sec5[6:10] = struct.pack(">f", 0.0)          # reference value
    sec5[10:12] = (0).to_bytes(2, "big", signed=True)
    sec5[12:14] = (0).to_bytes(2, "big", signed=True)
    sec5[14] = 8                                  # bits per value
    sec7 = bytes([5, 10])
    inner = section(3, bytes(sec3)) + section(5, bytes(sec5)) + section(7, sec7)
    total = 16 + len(inner) + 4
    header = b"GRIB" + b"\x00\x00" + b"\x00" + b"\x02" + total.to_bytes(8, "big")
    data = header + inner + b"7777"
    result = live_tiles._decode_grib2_simple(data)
    assert result is not None
    values, meta = result
    assert list(np.asarray(values)) == [5.0, 10.0]
    assert meta.get("nx") == 2 and meta.get("ny") == 1
    assert meta.get("shape") == (1, 2)


def test_mrms_listing_falls_back_to_compact_date_layout():
    key = "CONUS/MergedReflectivityQCComposite_00.50/20260619/MRMS_MergedReflectivityQCComposite_00.50_20260619-120500.grib2.gz"
    listing = f"<?xml version='1.0'?><ListBucketResult><Contents><Key>{key}</Key></Contents></ListBucketResult>".encode()

    session = Session([
        (lambda url: "%2F20260619%2F" in url or "/20260619/" in url, Resp(200, listing)),
        ("noaa-mrms-pds", Resp(404)),
    ])
    got_key, _url, stamp = live_tiles.find_latest_mrms_key("reflectivity", now=NOW, session=session)
    assert got_key == key
    assert stamp == datetime(2026, 6, 19, 12, 5, tzinfo=timezone.utc)


def test_iem_frame_probe_skips_not_yet_uploaded_newest_slot(tmp_path):
    candidates = live_tiles.build_iem_frames(now=NOW, limit=3)
    newest_ts = live_tiles.iem_timestamp(candidates[-1].timestamp)

    class ProbeSession:
        def __init__(self):
            self.urls = []

        def get(self, url, **kwargs):
            self.urls.append(url)
            if newest_ts in url:
                return Resp(404)
            return Resp(200, b"png")

    session = ProbeSession()
    frames = live_tiles.fetch_live_radar_frames(session=session, now=NOW, cache=None, limit=3)
    assert len(frames) == 2
    assert frames[-1].timestamp == candidates[-2].timestamp
    assert any(newest_ts in u for u in session.urls)


# ---------------------------------------------------------------------------
# GOES-19 colormap and lightning parsing/socket safety
# ---------------------------------------------------------------------------
def test_satellite_colormap_handles_nan_and_bad_bounds():
    values = np.array([[200.0, np.nan], [np.inf, 300.0]], dtype=np.float32)
    rgba = satellite._ir_colormap(values, 190.0, 310.0)
    assert rgba.shape == (2, 2, 4) and rgba.dtype == np.uint8
    assert rgba[0, 1, 3] == 0 and rgba[1, 0, 3] == 0
    vis = satellite._vis_colormap(values, 0.0, 1.0)
    assert vis.shape == (2, 2, 4)
    overlay = satellite.decode_abi_overlay(
        b"x", layer="ir",
        decoder=lambda raw: (values, {"lat_bounds": (float("nan"), 50.0), "lon_bounds": (-120.0, -80.0)}),
    )
    assert overlay.lat_min == 20.0 and overlay.lat_max == 55.0
    assert overlay.lon_min == -120.0 and overlay.lon_max == -80.0


def test_lightning_rejects_non_finite_and_closes_socket_on_failed_handshake(monkeypatch):
    assert lightning.parse_feed_payload({"lat": float("nan"), "lon": -97.0}) == []
    assert lightning.parse_feed_payload({"lat": 95.0, "lon": -97.0}) == []

    class FakeSock:
        closed = False

        def settimeout(self, timeout):
            pass

        def sendall(self, data):
            pass

        def recv(self, n):
            raise OSError("connection reset during handshake")

        def close(self):
            self.closed = True

    fake = FakeSock()
    monkeypatch.setattr(lightning.socket, "create_connection", lambda *a, **k: fake)
    with pytest.raises(lightning._WebSocketError):
        lightning.StdlibWebSocket("ws://example.test/")
    assert fake.closed is True

    # NaN cell coordinates must not crash jump detection.
    cell = type("Cell", (), {"cell_id": "c1", "centroid_lat": float("nan"), "centroid_lon": -97.0})()
    out = lightning.detect_lightning_jumps([], [cell], now=NOW)
    assert out == {}
