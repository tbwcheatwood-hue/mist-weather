"""Alert polygon geometry, hit-testing, colours and live-only drawing tests.

These tests use fixtures only (no network). They cover the Radar Room alert
polygon path end to end: GeoJSON parsing, holes and multi-polygons, point-only
and no-geometry alerts, stale/unavailable feeds, replay exclusion, category
colours, click hit-testing and pan/zoom projection consistency.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mist_weather.analysis.alerts import build_alert_feed
from mist_weather.contracts import AlertFeed, AppMode, OfficialAlert, Place
from mist_weather.radar.live_tiles import (
    ALERT_COLORS,
    alert_category,
    alert_severity_color,
    find_alert_at,
    point_in_alert,
)
from mist_weather.state import AppState
from mist_weather.ui.radar_room import (
    RadarRoomWorkspace,
    geometry_to_path,
    has_polygon_geometry,
)

NOW = datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc)
EXPIRES = datetime(2026, 6, 19, 22, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _ring(lon0: float, lat0: float, lon1: float, lat1: float) -> list[list[float]]:
    return [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]


def _feature(
    event: str,
    geometry: dict | None,
    *,
    ident: str = "",
    sender: str = "NWS Norman OK",
    area: str = "Cleveland County, OK",
    instruction: str = "Take shelter now in a basement or interior room.",
    headline: str = "",
) -> dict:
    return {
        "id": f"https://api.weather.gov/alerts/{ident or event.replace(' ', '-').lower()}",
        "type": "Feature",
        "geometry": geometry,
        "properties": {
            "id": f"https://api.weather.gov/alerts/{ident or event.replace(' ', '-').lower()}",
            "event": event,
            "areaDesc": area,
            "senderName": sender,
            "headline": headline or f"{event} for {area}",
            "description": f"Official {event} text.",
            "instruction": instruction,
            "severity": "Severe",
            "status": "Actual",
            "messageType": "Alert",
            "sent": "2026-06-19T11:30:00+00:00",
            "effective": "2026-06-19T11:30:00+00:00",
            "expires": EXPIRES.isoformat(),
        },
    }


def _tornado_feature() -> dict:
    return _feature(
        "Tornado Warning",
        {"type": "Polygon", "coordinates": [_ring(-97.62, 35.25, -97.39, 35.48)]},
        ident="tornado-1",
        instruction="TAKE COVER NOW! Move to a basement.",
    )


def _severe_feature() -> dict:
    return _feature(
        "Severe Thunderstorm Warning",
        {"type": "Polygon", "coordinates": [_ring(-97.30, 35.10, -97.10, 35.24)]},
        ident="severe-1",
    )


def _make_state(tmp_path, qapp, features, *, mode: str = "live", cached: bool = False) -> AppState:
    s = AppState(home=tmp_path, offline=True, place_id="moore-ok")
    s.app_mode = AppMode.LIVE
    s.offline = False
    s.place = Place("moore-ok", "Moore", "OK", 35.3395, -97.4867, "America/Chicago")
    if mode == "replay":
        s.alerts = build_alert_feed(features, fetched_at=NOW, now=NOW, mode="replay")
    elif mode == "unavailable":
        s.alerts = build_alert_feed(None, fetched_at=NOW, now=NOW, error="timeout")
    else:
        s.alerts = build_alert_feed(features, fetched_at=NOW, now=NOW, mode="cached" if cached else "live", cached=cached)
    return s


def _make_room(qapp, tmp_path, monkeypatch, features, **kwargs):
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    monkeypatch.setenv("MIST_DISABLE_SPC", "1")
    state = _make_state(tmp_path, qapp, features, **kwargs)
    room = RadarRoomWorkspace(state)
    room.resize(1160, 820)
    room.show()
    qapp.processEvents()
    return state, room


def _close(qapp, state, room):
    room._live_timer.stop()
    room.close()
    room.deleteLater()
    state._play_timer.stop()
    state._weather_token += 1
    state._ai_token += 1
    qapp.processEvents()


# ---- geometry parsing -------------------------------------------------------


def _project(lat, lon):
    return QPointF((lon + 100.0) * 100.0, (40.0 - lat) * 100.0)


def test_polygon_with_hole_builds_path_and_odd_even_fill():
    outer = _ring(-97.6, 35.2, -97.2, 35.6)
    hole = _ring(-97.5, 35.3, -97.3, 35.5)
    geom = {"type": "Polygon", "coordinates": [outer, hole]}
    path = geometry_to_path(geom, _project)
    assert not path.isEmpty()
    assert path.fillRule() == Qt.OddEvenFill
    assert len(path.toSubpathPolygons()) == 2

    # Ring is closed by GeoJSON and by the path; point inside hole is excluded.
    assert path.contains(_project(35.25, -97.55))       # outer ring, outside hole
    assert not path.contains(_project(35.40, -97.40))  # inside the hole
    assert not path.contains(_project(36.0, -97.4))    # outside everything


def test_multi_ring_multipolygon_hit_testing_and_holes():
    outer_a = _ring(-97.6, 35.2, -97.4, 35.4)
    hole_a = _ring(-97.55, 35.25, -97.45, 35.35)
    outer_b = _ring(-97.2, 35.5, -97.0, 35.7)
    geom = {
        "type": "MultiPolygon",
        "coordinates": [[outer_a, hole_a], [outer_b]],
    }
    assert has_polygon_geometry(geom)

    alert = OfficialAlert(id="multi", event="Tornado Warning", geometry=geom)
    assert point_in_alert(35.22, -97.58, alert)      # polygon A, outside hole
    assert not point_in_alert(35.30, -97.50, alert)  # inside hole A
    assert point_in_alert(35.60, -97.10, alert)      # polygon B
    assert not point_in_alert(35.45, -97.30, alert)  # gap between polygons

    path = geometry_to_path(geom, _project)
    assert not path.isEmpty()
    assert len(path.toSubpathPolygons()) == 3
    # Bounding box spans both polygons (longitude -97.6 to -97.0, latitude 35.2 to 35.7).
    rect = path.boundingRect()
    assert rect.width() == pytest.approx(60.0, abs=0.2)
    assert rect.height() == pytest.approx(50.0, abs=0.2)


def test_malformed_and_non_finite_geometry_is_skipped_safely():
    good = _ring(-97.6, 35.2, -97.4, 35.4)
    bad_nan = [[-97.5, float("nan")], [-97.4, 35.2], [-97.4, 35.4], [-97.5, float("nan")]]
    bad_inf = [[float("inf"), 35.2], [-97.4, 35.2], [-97.4, 35.4], [float("inf"), 35.4]]
    bad_text = [["x", "y"], [-97.4, 35.2], [-97.4, 35.4]]
    short = [[-97.5, 35.2], [-97.4, 35.2]]

    # A bad ring inside a MultiPolygon must not drop the valid polygon or raise.
    geom = {"type": "MultiPolygon", "coordinates": [[bad_nan], [bad_inf], [bad_text], [short], [good]]}
    path = geometry_to_path(geom, _project)
    assert not path.isEmpty()
    assert len(path.toSubpathPolygons()) == 1
    assert path.boundingRect().width() == pytest.approx(20.0, abs=0.2)
    assert has_polygon_geometry(geom)

    only_bad = {"type": "Polygon", "coordinates": [bad_nan]}
    assert geometry_to_path(only_bad, _project).isEmpty()
    assert not has_polygon_geometry(only_bad)

    # Malformed containers never raise.
    for junk in (None, {}, {"type": "Polygon"}, {"type": "Polygon", "coordinates": "x"},
                 {"type": "MultiPolygon", "coordinates": [None, "x", 5]}):
        assert geometry_to_path(junk, _project).isEmpty()
        assert not has_polygon_geometry(junk)


# ---- category colours -------------------------------------------------------


def test_alert_category_and_colours_per_event():
    cases = {
        "Tornado Warning": "tornado_warning",
        "Severe Thunderstorm Warning": "severe_warning",
        "Flash Flood Warning": "flash_flood_warning",
        "Special Weather Statement": "advisory",
        "Winter Storm Warning": "severe_warning",
        "Tornado Watch": "watch",
        "Heat Advisory": "advisory",
        "Air Quality Alert": "other",
    }
    for event, category in cases.items():
        alert = OfficialAlert(id=event, event=event)
        assert alert_category(alert) == category, event
        assert alert_severity_color(alert) == ALERT_COLORS[category], event
    assert ALERT_COLORS["tornado_warning"] == "#ff3b5c"
    assert alert_severity_color(OfficialAlert(id="x", event="Unknown Product")) == ALERT_COLORS["other"]


# ---- live rendering, point-only and no-geometry alerts ----------------------


def test_point_only_and_no_geometry_alerts_are_listed_but_not_drawn(qapp, tmp_path, monkeypatch):
    point_feature = _feature("Flood Warning", {"type": "Point", "coordinates": [-97.5, 35.3]}, ident="point-1")
    no_geom_feature = _feature("Flood Advisory", None, ident="nogeom-1")
    empty_coords = _feature("Wind Advisory", {"type": "Polygon", "coordinates": []}, ident="empty-1")
    state, room = _make_room(qapp, tmp_path, monkeypatch, [point_feature, no_geom_feature, empty_coords])
    try:
        feed = state.alerts
        assert feed.state == "active"
        assert len(feed.current_alerts()) == 3
        for alert in feed.current_alerts():
            assert not has_polygon_geometry(alert.geometry)
            assert geometry_to_path(alert.geometry, room.map_view.latlon_to_screen).isEmpty()
            assert find_alert_at(feed, 35.3, -97.5) is None
            # Point hit test uses polygon logic only: a Point never covers an area.
            assert not point_in_alert(35.3, -97.5, alert)

        # The live location layer lists every alert and says it has no polygon.
        room.set_layer("live")
        qapp.processEvents()
        body = room.inspector.body_label.text()
        assert "Flood Warning" in body and "Flood Advisory" in body and "Wind Advisory" in body
        assert body.count("no geometry — see text alert") == 3
        assert "polygon on map" not in body
        assert "3 ACTIVE ALERTS" in room.inspector.quality_pill.text()

        # Live location layer paints without polygons and without crashing.
        image = room.map_view.grab().toImage()
        assert not image.isNull()
    finally:
        _close(qapp, state, room)


def test_multiple_alerts_draw_all_polygons_and_list_each_alert(qapp, tmp_path, monkeypatch):
    state, room = _make_room(qapp, tmp_path, monkeypatch, [_tornado_feature(), _severe_feature()])
    try:
        feed = state.alerts
        assert len(feed.current_alerts()) == 2
        for alert in feed.current_alerts():
            path = geometry_to_path(alert.geometry, room.map_view.latlon_to_screen)
            assert not path.isEmpty()
            assert path.boundingRect().width() > 10 and path.boundingRect().height() > 10
        # The live location layer lists both alerts with polygon status.
        room.set_layer("live")
        qapp.processEvents()
        assert "2 ACTIVE ALERTS" in room.inspector.quality_pill.text()
        body = room.inspector.body_label.text()
        assert "Tornado Warning" in body and "Severe Thunderstorm Warning" in body
        assert body.count("polygon on map") == 2
        assert room.inspector.meta_label.text().startswith("2 active official alert")

        img = room.map_view.grab().toImage()
        assert not img.isNull()
        # Hit-test order follows feed order: first covering alert wins.
        inside_both = OfficialAlert(
            id="overlap", event="Tornado Warning",
            geometry={"type": "Polygon", "coordinates": [_ring(-97.6, 35.0, -97.0, 35.6)]},
        )
        overlap_feed = AlertFeed(state="active", alerts=[inside_both, feed.alerts[0]], fetched_at=NOW, valid_at=NOW)
        assert find_alert_at(overlap_feed, 35.3, -97.5) is inside_both
    finally:
        _close(qapp, state, room)


def test_stale_cached_feed_keeps_alerts_but_marks_them_stale(qapp, tmp_path, monkeypatch):
    state, room = _make_room(qapp, tmp_path, monkeypatch, [_tornado_feature()], cached=True)
    try:
        feed = state.alerts
        assert feed.state == "active"
        assert feed.detail.startswith("Cached alert feed (stale")
        assert len(feed.current_alerts()) == 1
        room.set_layer("live")
        qapp.processEvents()
        assert room.inspector.meta_label.text().startswith("Cached alert feed (stale")
        assert "Tornado Warning" in room.inspector.body_label.text()
        assert not room.map_view.grab().toImage().isNull()
        alert = find_alert_at(feed, 35.3, -97.5)
        assert alert is not None and alert.event == "Tornado Warning"
    finally:
        _close(qapp, state, room)


def test_unavailable_feed_never_draws_or_claims_all_clear(qapp, tmp_path, monkeypatch):
    state, room = _make_room(qapp, tmp_path, monkeypatch, [], mode="unavailable")
    try:
        feed = state.alerts
        assert feed.state == "unavailable"
        assert feed.current_alerts() == []
        assert find_alert_at(feed, 35.3, -97.5) is None
        room.set_layer("live")
        qapp.processEvents()
        assert room.inspector.quality_pill.text() == "FEED UNAVAILABLE"
        combined = (room.inspector.meta_label.text() + " " + room.inspector.body_label.text()).lower()
        assert "not an all-clear" in combined
        assert not room.map_view.grab().toImage().isNull()
        # Clicking the live location layer with an unavailable feed keeps honest wording.
        room._on_live_picked(35.3, -97.5, None)
        combined = (room.inspector.meta_label.text() + " " + room.inspector.body_label.text()).lower()
        assert "not an all-clear" in combined or "never treated as 'no alerts'" in combined
    finally:
        _close(qapp, state, room)


def test_replay_alerts_are_never_current_or_drawn(qapp, tmp_path, monkeypatch):
    state, room = _make_room(qapp, tmp_path, monkeypatch, [_tornado_feature()], mode="replay")
    try:
        feed = state.alerts
        assert feed.state == "replay"
        assert feed.current_alerts() == []
        assert find_alert_at(feed, 35.3, -97.5) is None
        room.set_layer("live_radar")
        qapp.processEvents()
        assert room.map_view.layer_mode == "live_radar"
        assert room.map_view.current_alert is None
        # No replay alert ever becomes a clickable current alert.
        center = room.map_view.latlon_to_screen(35.3, -97.5)
        QTest.mouseClick(room.map_view, Qt.LeftButton, Qt.NoModifier, QPoint(int(center.x()), int(center.y())))
        qapp.processEvents()
        assert room.map_view.last_live_pick is not None
        assert room.map_view.last_live_pick[2] is None
        assert room.map_view.current_alert is None
        assert "not current" in (room.inspector.body_label.text() + room.inspector.meta_label.text()).lower()
        assert not room.map_view.grab().toImage().isNull()
    finally:
        _close(qapp, state, room)


def test_replay_layer_painting_ignores_active_live_alerts(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_LIVE_RADAR", "1")
    monkeypatch.setenv("MIST_DISABLE_LIVE_TILES", "1")
    monkeypatch.setenv("MIST_DISABLE_SPC", "1")
    state = _make_state(tmp_path, qapp, [])
    room = RadarRoomWorkspace(state)
    room.resize(1160, 820)
    room.show()
    qapp.processEvents()
    try:
        room.set_layer("replay")
        qapp.processEvents()
        drawn = []
        original = room.map_view._draw_alerts

        def spy(p):
            drawn.append(True)
            return original(p)

        room.map_view._draw_alerts = spy
        state.alerts = build_alert_feed([_tornado_feature()], fetched_at=NOW, now=NOW, mode="live")
        state.alertsChanged.emit()
        qapp.processEvents()
        assert not room.map_view.grab().toImage().isNull()
        # The replay paint path never calls alert polygon drawing, even with a live feed.
        assert drawn == []
        # The live location layer does call it.
        room.set_layer("live")
        qapp.processEvents()
        room.map_view.grab()
        assert drawn and all(drawn)
    finally:
        _close(qapp, state, room)


# ---- click hit-testing and inspector details --------------------------------


def test_live_radar_click_inside_outside_and_details(qapp, tmp_path, monkeypatch):
    state, room = _make_room(qapp, tmp_path, monkeypatch, [_tornado_feature(), _severe_feature()])
    try:
        room.set_layer("live_radar")
        qapp.processEvents()
        mv = room.map_view

        # Inside the Tornado Warning polygon.
        inside = mv.latlon_to_screen(35.36, -97.50)
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(inside.x()), int(inside.y())))
        qapp.processEvents()
        assert mv.current_alert is not None
        assert mv.current_alert.event == "Tornado Warning"
        assert room.inspector.title_label.text() == "Tornado Warning"
        body = room.inspector.body_label.text()
        assert "Cleveland County, OK" in body            # area
        assert "TAKE COVER NOW!" in body                 # original instruction
        assert "Tornado Warning for Cleveland County" in body  # headline
        meta = room.inspector.meta_label.text()
        assert "Expires" in meta and "NWS Norman OK" in meta and "Severe" in meta
        assert "Source: NWS official alerts feed" in room.inspector.source_label.text()
        # Floating inspection card appears and covers its own rect.
        mv.grab()
        assert mv._alert_card_rect is not None
        assert room.map_view.alert_card_at_screen(
            mv._alert_card_rect.center().x(), mv._alert_card_rect.center().y()
        )
        # Clicking the card itself does not dismiss the alert.
        card = mv._alert_card_rect.center()
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(card.x()), int(card.y())))
        qapp.processEvents()
        assert mv.current_alert is not None and mv.current_alert.event == "Tornado Warning"

        # Inside the second (Severe Thunderstorm) polygon.
        inside2 = mv.latlon_to_screen(35.17, -97.20)
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(inside2.x()), int(inside2.y())))
        qapp.processEvents()
        assert mv.current_alert is not None and mv.current_alert.event == "Severe Thunderstorm Warning"
        assert "SEVERE WEATHER WARNING" in room.inspector.quality_pill.text()

        # Outside every polygon: no alert, honest outside wording.
        outside = mv.latlon_to_screen(35.70, -97.70)
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(outside.x()), int(outside.y())))
        qapp.processEvents()
        assert mv.current_alert is None
        assert room.inspector.title_label.text() == "Map location (live radar)"
        assert "No active alert polygon covers this point" in room.inspector.body_label.text()
        mv.grab()
        assert mv._alert_card_rect is None

        # Alerts toggle off: polygons and hit-testing stop, so a click finds no alert.
        room.toggle_alerts.setChecked(False)
        qapp.processEvents()
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(inside.x()), int(inside.y())))
        qapp.processEvents()
        assert mv.current_alert is None
        room.toggle_alerts.setChecked(True)
        qapp.processEvents()
    finally:
        _close(qapp, state, room)


def test_live_location_layer_click_inspects_alert_and_restores_panel(qapp, tmp_path, monkeypatch):
    state, room = _make_room(qapp, tmp_path, monkeypatch, [_tornado_feature(), _severe_feature()])
    try:
        room.set_layer("live")
        qapp.processEvents()
        mv = room.map_view
        assert room.inspector.title_label.text() == "Active official alerts"
        assert room.inspector.body_label.text().count("polygon on map") == 2

        inside = mv.latlon_to_screen(35.36, -97.50)
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(inside.x()), int(inside.y())))
        qapp.processEvents()
        assert mv.current_alert is not None and mv.current_alert.event == "Tornado Warning"
        assert "TAKE COVER NOW!" in room.inspector.body_label.text()
        assert "Cleveland County, OK" in room.inspector.body_label.text()
        # The floating card draws in the alerts-only layer too.
        image = mv.grab().toImage()
        assert not image.isNull()
        assert mv._alert_card_rect is not None

        # Clicking empty space dismisses the card and restores the alert list.
        outside = mv.latlon_to_screen(35.70, -97.70)
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(outside.x()), int(outside.y())))
        qapp.processEvents()
        assert mv.current_alert is None
        assert room.inspector.title_label.text() == "Active official alerts"
        assert "2 ACTIVE ALERTS" in room.inspector.quality_pill.text()
    finally:
        _close(qapp, state, room)


# ---- pan / zoom projection consistency --------------------------------------


def test_projection_roundtrip_and_path_track_pan_zoom(qapp, tmp_path, monkeypatch):
    state, room = _make_room(qapp, tmp_path, monkeypatch, [_tornado_feature()])
    try:
        room.set_layer("live_radar")
        qapp.processEvents()
        mv = room.map_view
        geom = _tornado_feature()["geometry"]
        vertices = [(lat, lon) for lon, lat in geom["coordinates"][0]]

        def assert_consistent():
            # Every vertex projects to screen and back to the same lat/lon.
            for lat, lon in vertices:
                pt = mv.latlon_to_screen(lat, lon)
                back_lat, back_lon = mv.screen_to_latlon(pt.x(), pt.y())
                assert back_lat == pytest.approx(lat, abs=1e-6)
                assert back_lon == pytest.approx(lon, abs=1e-6)
            # Path bounding box matches the projected vertices.
            path = geometry_to_path(geom, mv.latlon_to_screen)
            assert not path.isEmpty()
            rect = path.boundingRect()
            xs = [mv.latlon_to_screen(lat, lon).x() for lat, lon in vertices]
            ys = [mv.latlon_to_screen(lat, lon).y() for lat, lon in vertices]
            assert rect.left() == pytest.approx(min(xs), abs=0.6)
            assert rect.right() == pytest.approx(max(xs), abs=0.6)
            assert rect.top() == pytest.approx(min(ys), abs=0.6)
            assert rect.bottom() == pytest.approx(max(ys), abs=0.6)

        assert_consistent()
        base = mv.latlon_to_screen(35.36, -97.50)

        # Pan changes screen position by exactly the pan delta; inverse follows.
        mv.pan_x += 64.0
        mv.pan_y -= 28.0
        mv.update()
        qapp.processEvents()
        moved = mv.latlon_to_screen(35.36, -97.50)
        assert moved.x() - base.x() == pytest.approx(64.0, abs=1e-6)
        assert moved.y() - base.y() == pytest.approx(-28.0, abs=1e-6)
        assert_consistent()

        # Hit-testing follows the panned projection: the projected point is inside.
        alert = state.alerts.current_alerts()[0]
        lat, lon = mv.screen_to_latlon(moved.x(), moved.y())
        assert point_in_alert(lat, lon, alert)
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(moved.x()), int(moved.y())))
        qapp.processEvents()
        assert mv.current_alert is not None and mv.current_alert.id == alert.id

        # Zoom scales distances around the view centre consistently.
        mv.reset_view()
        center = mv.latlon_to_screen(35.3395, -97.4867)
        before = mv.latlon_to_screen(35.36, -97.50)
        mv.zoom = 2.0
        mv.update()
        qapp.processEvents()
        center_z = mv.latlon_to_screen(35.3395, -97.4867)
        after = mv.latlon_to_screen(35.36, -97.50)
        assert center_z.x() == pytest.approx(center.x(), abs=1e-6)
        assert center_z.y() == pytest.approx(center.y(), abs=1e-6)
        assert (after.x() - center_z.x()) == pytest.approx(2.0 * (before.x() - center.x()), abs=1e-6)
        assert (after.y() - center_z.y()) == pytest.approx(2.0 * (before.y() - center.y()), abs=1e-6)
        assert_consistent()
        # A click at the zoomed polygon centre still inspects the alert.
        inside = mv.latlon_to_screen(35.36, -97.50)
        QTest.mouseClick(mv, Qt.LeftButton, Qt.NoModifier, QPoint(int(inside.x()), int(inside.y())))
        qapp.processEvents()
        assert mv.current_alert is not None and mv.current_alert.id == alert.id
    finally:
        _close(qapp, state, room)
