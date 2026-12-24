"""Regression tests for audit fixes in radar math and analysis logic."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from mist_weather.analysis import alert_history, alerts, forecast_alerts, notify_rules, snapshot
from mist_weather.contracts import (
    QUALITY_GATE,
    QUALITY_NONE,
    FeedStatus,
    LightningStrike,
    Observation,
    Place,
    StormCellTrack,
    WeatherSnapshot,
)
from mist_weather.radar import colormap, pack as pack_mod, storm_cells


def test_colormap_nonfinite_values_are_transparent_and_ref_rf_overlay():
    for prod in ("REF", "VEL", "CC", "ZDR", "KDP", "ET", "VIL", "HC"):
        values = np.array([np.nan, np.inf, -np.inf, 1.0], dtype=np.float32)
        rgb = colormap.product_to_rgb(prod, values)
        assert rgb.shape == (4, 3)
        assert rgb[:3].tolist() == [[0, 0, 0]] * 3
    q = np.full((2, 2), QUALITY_GATE, dtype=np.uint8)
    vals = np.full((2, 2), 30.0, dtype=np.float32)
    rf = np.array([[True, False], [False, False]])
    rgba = colormap.product_to_rgba_image("REF", vals, q, rf_mask=rf)
    assert tuple(rgba[0, 0, :3]) == colormap.RF_PURPLE
    assert rgba[0, 0, 3] > 0
    # Velocity image must not paint non-finite gates with opaque alpha.
    vel = np.array([[np.nan, np.inf], [10.0, -10.0]], dtype=np.float32)
    v_rgba = colormap.product_to_rgba_image("VEL", vel, q)
    assert v_rgba[0, 0, 3] == 0 and v_rgba[0, 1, 3] == 0
    assert v_rgba[1, 0, 3] > 0


def test_dealias_velocity_handles_multiple_folds_and_bad_nyquist():
    raw = np.array([100.0, -100.0, 260.0, 30.0, 80.0, np.nan, np.inf], dtype=np.float32)
    out = colormap.dealias_velocity(raw, 80.0)
    assert out[0] == pytest.approx(-60.0)
    assert out[1] == pytest.approx(60.0)
    assert out[2] == pytest.approx(-60.0)   # 260 folded by two intervals
    assert out[3] == pytest.approx(30.0)
    assert out[4] == pytest.approx(80.0)    # exactly at Nyquist stays
    assert np.isnan(out[5])
    for bad in (None, 0.0, -5.0, float("nan"), float("inf"), "oops"):
        same = colormap.dealias_velocity(raw, bad)
        assert np.array_equal(same, raw, equal_nan=True)


def test_storm_cells_edge_cases_do_not_warn_or_invent_values():
    assert storm_cells._vil_proxy(float("nan"), 12.0, 0.5) == 0.0
    assert storm_cells._vil_proxy(60.0, float("inf"), 0.5) == 0.0
    assert storm_cells.motion_vector_nm_per_min(float("nan"), 90.0) == (0.0, 0.0)
    assert storm_cells.closest_approach(float("nan"), -97.0, 30.0, 90.0, 35.0, -96.8) == (None, None)
    assert storm_cells.heading_cardinal(float("nan")) == "—"

    # All-NaN volume must not raise a NumPy "All-NaN slice" warning path.
    vol = SimpleNamespace(
        composite_dbz=None, dbz=np.full((2, 4, 4), np.nan, dtype=np.float32),
    )
    grid = storm_cells._composite_grid(vol)
    assert grid is not None and np.all(np.isnan(grid))
    assert storm_cells.detect_cores(vol) == []

    # Baseline window equal to the recent window must not divide by zero.
    now = 10_000.0
    rate, jumped = storm_cells.lightning_jump_rate(
        [now - 10 * i for i in range(1, 10)], now, window_minutes=5.0, baseline_minutes=5.0,
    )
    assert rate == pytest.approx(9 / 5.0)
    assert jumped is True
    assert storm_cells.lightning_jump_rate([float("nan"), now - 5], now) == (pytest.approx(0.2), False)


def test_compute_watch_impacts_replaces_stale_impacts_and_eta():
    tr = StormCellTrack(
        cell_id="T-01", centroid_lat=35.0, centroid_lon=-97.5,
        peak_dbz=60.0, speed_mph=30.0, heading_deg=90.0,
    )
    first = storm_cells.compute_watch_impacts([tr], [("a", "A", 35.0, -97.2)])
    assert [w.location_id for w in tr.watch_impacts] == ["a"]
    eta_first = tr.eta_minutes
    assert first[0].eta_minutes is not None
    second = storm_cells.compute_watch_impacts([tr], [("b", "B", 35.0, -97.0)])
    assert second[0].location_id == "b"
    assert [w.location_id for w in tr.watch_impacts] == ["b"]
    assert tr.eta_minutes is not None and tr.eta_minutes >= eta_first


def test_polygon_holes_and_multipolygons_are_not_inside():
    outer = [[-98.0, 34.0], [-97.0, 34.0], [-97.0, 36.0], [-98.0, 36.0], [-98.0, 34.0]]
    hole = [[-97.6, 34.5], [-97.4, 34.5], [-97.4, 35.5], [-97.6, 35.5], [-97.6, 34.5]]
    alert = {"geometry": {"type": "Polygon", "coordinates": [outer, hole]}}
    assert notify_rules.alert_contains_point(alert, 34.2, -97.8) is True
    assert notify_rules.alert_contains_point(alert, 35.0, -97.5) is False  # inside hole
    assert notify_rules.alert_contains_point(alert, 37.0, -97.5) is False
    pts = [{"id": "p1", "lat": 35.0, "lon": -97.5}, {"id": "p2", "lat": 34.2, "lon": -97.8}]
    assert [p["id"] for p in notify_rules.points_inside_alert(alert, pts)] == ["p2"]
    assert [p["id"] for p in notify_rules.alert_intersects_points(alert, pts)] == ["p2"]

    second = [[-96.0, 34.0], [-95.0, 34.0], [-95.0, 35.0], [-96.0, 35.0], [-96.0, 34.0]]
    multi = {"geometry": {"type": "MultiPolygon", "coordinates": [[outer, hole], [second]]}}
    assert notify_rules.alert_contains_point(multi, 34.5, -95.5) is True
    assert notify_rules.alert_contains_point(multi, 35.0, -97.5) is False


def test_lightning_has_data_and_cone_intersection_flag():
    assert notify_rules.lightning_jump_assessment(None, 35.0, -97.0)["has_data"] is False
    assert notify_rules.lightning_jump_assessment([], 35.0, -97.0)["has_data"] is False
    strike = LightningStrike(lat=35.0, lon=-97.0, age_seconds=10.0)
    assert notify_rules.lightning_jump_assessment([strike], 35.0, -97.0)["has_data"] is True

    cell = StormCellTrack(
        cell_id="T-02", centroid_lat=35.0, centroid_lon=-97.5,
        peak_dbz=55.0, speed_mph=30.0, heading_deg=90.0,
    )
    # Point north of the due-east track: has an ETA to the closest point but is
    # outside the narrow forward cone, so intersects_cone must stay False.
    off_cone = notify_rules.cell_eta_to_point(cell, 35.12, -97.35)
    assert off_cone["eta_minutes"] is not None
    hits = any(
        notify_rules.cell_cone_intersects_point(cell, 35.12, -97.35, lead)
        for lead in (15, 30, 45, 60)
    )
    assert off_cone["intersects_cone"] is bool(hits)


def test_alert_geometry_collection_and_knot_wind_tags():
    feature = {
        "properties": {"id": "urn:oid:test-1", "event": "Severe Thunderstorm Warning",
                       "description": "WIND 60 KT"},
        "geometry": {"type": "GeometryCollection", "geometries": [
            {"type": "Point", "coordinates": [-97.0, 35.0]},
        ]},
    }
    alert = alerts.parse_alert_feature(feature)
    assert alert.geometry is not None
    tag = alerts.parse_warning_tags(alert)
    assert tag.wind_mph == pytest.approx(69.05, abs=0.1)


def test_dispatch_reservation_blocks_duplicate_and_releases_on_failure(tmp_path):
    deduper = alert_history.DispatchDeduper(cooldown_seconds=600)
    now = datetime(2026, 6, 19, 0, 0, tzinfo=timezone.utc)
    assert deduper.try_begin("k1", now=now) is True
    assert deduper.try_begin("k1", now=now) is False
    deduper.release("k1")
    assert deduper.try_begin("k1", now=now) is True
    deduper.mark_sent("k1", now=now)
    assert deduper.try_begin("k1", now=now) is False

    deduper2 = alert_history.DispatchDeduper(cooldown_seconds=600)

    class FailingSession:
        def post(self, *args, **kwargs):
            raise OSError("down")

    config = SimpleNamespace(
        enabled=True, webhook_url="https://example.test/hook", ntfy_topic="",
        ntfy_server="", hermes_url="", timeout=1.0,
    )
    alert = {"id": "a1", "event": "Tornado Warning", "headline": "Tornado Warning"}
    results = alert_history.dispatch_outbound(
        alert, "new", config, deduper2, session=FailingSession(), now=now,
    )
    assert results and results[0]["ok"] is False
    # Failed send must release the reservation so a later attempt can retry.
    assert deduper2.try_begin(alert_history.alert_change_key(alert, "new"), now=now) is True
    assert alert_history.validate_dispatch_url("https://example.test/a b")[0] is False
    assert alert_history.validate_dispatch_url("https://user:pw@example.test/h")[0] is False


def test_forecast_notice_naive_valid_time_and_snapshot_naive_now():
    tz = "America/Denver"
    snap = WeatherSnapshot(
        location=Place("denver-co", "Denver", "CO", 39.7392, -104.9903, tz),
        timezone=tz, mode="live",
        current=Observation("KDEN", "Denver", datetime(2026, 6, 18, 16, 0), temperature_f=70.0),
        forecast_status=FeedStatus(state="fresh"),
    )
    data = snapshot.build_snapshot(snap, now=datetime(2026, 6, 18, 16, 0))
    assert data["generated_at"].endswith("Z")
    notice = forecast_alerts._notice(
        snap, kind="rain_onset", key_suffix="x", headline="h", detail="d", severity="info",
        valid_time=datetime(2026, 6, 18, 18, 0), source="test",
    )
    assert notice.valid_time is not None and notice.valid_time.tzinfo is not None
    assert "20260618T18" in notice.key


def test_pack_checksum_traversal_and_corrupt_npz(tmp_path):
    src = pack_mod.DEFAULT_PACK_DIR
    good = tmp_path / "good"
    shutil.copytree(src, good)
    pack = pack_mod.StormPack(good)
    frame = next(f for f in pack.frames if not f.missing)
    assert pack.load_frame(frame.frame_id) is not None

    tampered = tmp_path / "tampered"
    shutil.copytree(src, tampered)
    path = tampered / "frame_KTLX-20130520-201229.npz"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="checksum"):
        pack_mod.StormPack(tampered)

    no_sums = tmp_path / "nosums"
    shutil.copytree(src, no_sums)
    (no_sums / "SHA256SUMS.json").unlink()
    manifest_path = no_sums / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    target = next(f for f in manifest["frames"] if not f["missing"])
    target["file"] = "../../outside.npz"
    manifest_path.write_text(json.dumps(manifest))
    unsafe_pack = pack_mod.StormPack(no_sums)
    with pytest.raises(ValueError, match="unsafe"):
        unsafe_pack.load_frame(target["frame_id"])

    corrupt = tmp_path / "corrupt"
    shutil.copytree(src, corrupt)
    (corrupt / "SHA256SUMS.json").unlink()
    target = next(f for f in manifest["frames"] if not f["missing"] and f.get("file") != "../../outside.npz")
    bad_pack = pack_mod.StormPack(corrupt)
    bad_ref = next(f for f in bad_pack.frames if not f.missing and f.frame_id == target["frame_id"])
    frame_file = corrupt / target["file"]
    frame_file.write_bytes(b"not an npz archive")
    with pytest.raises(ValueError, match="unreadable"):
        bad_pack.load_frame(bad_ref.frame_id)
