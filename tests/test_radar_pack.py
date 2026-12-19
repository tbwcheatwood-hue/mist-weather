"""Offline storm pack integrity, masks, sampling and gap handling."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from mist_weather.contracts import QUALITY_GATE, QUALITY_GRIDDED, QUALITY_NONE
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
