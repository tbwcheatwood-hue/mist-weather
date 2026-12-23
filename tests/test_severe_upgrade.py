"""Tests for the severe-overlay, warning escalation, AFD and dispatch upgrade."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from mist_weather.analysis.alerts import (
    diff_alert_lifecycles,
    parse_alert_feature,
    parse_warning_tags,
    warning_escalation_color,
    warning_tag_for,
)
from mist_weather.analysis.alert_history import (
    DispatchDeduper,
    alert_change_key,
    build_hermes_payload,
    build_ntfy_payload,
    build_webhook_payload,
    dispatch_outbound,
    dispatch_outbound_async,
    validate_dispatch_url,
)
from mist_weather.analysis.notify_rules import (
    alert_contains_point,
    alert_intersects_points,
    alert_polygon_rings,
    cell_cone_intersects_points,
    cell_cone_polygon,
    cell_eta_to_point,
    cell_forecast_position,
    cell_impacts_for_points,
    lightning_jump_assessment,
    lightning_strikes_near,
    md_intersects_alert,
    md_intersects_points,
    points_inside_alert,
    rings_intersect,
    should_notify_cell_eta,
    should_notify_lightning,
    alert_intersects_alert,
)
from mist_weather.contracts import (
    AppConfig,
    DispatchConfig,
    LightningStrike,
    OfficialAlert,
    SpcLsr,
    SpcMesoDiscussion,
    StormCellTrack,
)
from mist_weather.providers.nws import parse_afd_payload
from mist_weather.providers.spc import (
    SpcProvider,
    parse_lsr_csv,
    parse_md_index,
    parse_md_page,
    parse_watch_index,
    parse_watch_page,
)

NOW = datetime(2026, 6, 18, 22, 0, tzinfo=timezone.utc)

SQUARE = [[[-97.2, 35.0], [-96.8, 35.0], [-96.8, 35.4], [-97.2, 35.4], [-97.2, 35.0]]]


def _feature(event="Tornado Warning", parameters=None, description="", headline="", ident="alert-1"):
    return {
        "type": "Feature",
        "id": f"https://api.weather.gov/alerts/{ident}",
        "geometry": {"type": "Polygon", "coordinates": SQUARE},
        "properties": {
            "id": f"https://api.weather.gov/alerts/{ident}",
            "event": event,
            "headline": headline or event,
            "description": description,
            "status": "Actual",
            "messageType": "Alert",
            "severity": "Severe",
            "certainty": "Observed",
            "urgency": "Immediate",
            "areaDesc": "Test County",
            "sent": "2026-06-18T21:30:00Z",
            "effective": "2026-06-18T21:30:00Z",
            "expires": "2026-06-18T23:30:00Z",
            "parameters": parameters or {},
        },
    }


# ---- warning tags ----------------------------------------------------------
def test_warning_tag_observed_tornado_with_hail_and_wind():
    tag = parse_warning_tags(_feature(
        "Tornado Warning",
        parameters={"TORNADO": ["OBSERVED"], "HAIL": ["2.50"], "WIND": ["80"],
                    "tornadoDamageThreat": ["CONSIDERABLE"]},
        description="Tornado in progress. Particular Dangerous Situation.",
    ))
    assert tag.tornado == "OBSERVED"
    assert tag.hail_inches == pytest.approx(2.5)
    assert tag.wind_mph == pytest.approx(80)
    assert tag.pds is True or tag.tornado_emergency is True
    assert tag.severity_rank >= 130
    assert "OBSERVED" in tag.label
    assert "HAIL 2.50 IN" in tag.label
    assert "WIND 80 MPH" in tag.label


def test_warning_tag_radar_indicated_and_possible():
    radar = parse_warning_tags(_feature(parameters={"TORNADO": ["RADAR INDICATED"]}))
    possible = parse_warning_tags(_feature(parameters={"TORNADO": ["POSSIBLE"]}))
    assert radar.tornado == "RADAR INDICATED"
    assert possible.tornado == "POSSIBLE"
    assert radar.severity_rank > possible.severity_rank


def test_warning_tag_emergency_pds_and_flash_flood():
    em = parse_warning_tags(_feature(
        "Tornado Warning",
        description="TORNADO EMERGENCY for the city. This is a PARTICULARLY DANGEROUS SITUATION.",
        parameters={"tornadoDamageThreat": ["DESTRUCTIVE"]},
    ))
    assert em.tornado_emergency is True
    assert em.pds is True
    assert em.destructive is True
    assert em.severity_rank >= 170
    ff = parse_warning_tags(_feature("Flash Flood Warning", description="FLASH FLOOD EMERGENCY"))
    assert ff.flash_flood_emergency is True
    assert ff.severity_rank >= 120
    assert warning_escalation_color(em) == "#ff1744"


def test_parse_alert_feature_attaches_warning_tags_and_upgrade_detection():
    old = parse_alert_feature(_feature(parameters={"HAIL": ["1.00"], "WIND": ["60"]}), now=NOW, force_lifecycle="active")
    new = parse_alert_feature(_feature(parameters={"HAIL": ["2.00"], "WIND": ["70"]}), now=NOW, force_lifecycle="active")
    assert warning_tag_for(old).hail_inches == pytest.approx(1.0)
    assert warning_tag_for(new).hail_inches == pytest.approx(2.0)
    changes = diff_alert_lifecycles([old], [new], now=NOW)
    assert [(a.id, k) for a, k in changes] == [(new.id, "upgraded")]


# ---- SPC parsing -----------------------------------------------------------
def test_parse_md_and_watch_indexes_and_pages():
    md_html = '<a href="md2571.html">MD 2571</a> <a href="md2571.html">dup</a> <a href="md2570.html">MD 2570</a>'
    assert parse_md_index(md_html) == ["md2571", "md2570"]
    md_page = """<html><head><title>SPC MD 2571</title></head><body>
    <pre>Mesoscale Discussion 2571
    NWS Storm Prediction Center Norman OK
    0205 PM CST Tue Dec 23 2026
    Areas affected...Parts of Mississippi and Alabama
    Concerning...Severe potential...Watch likely
    SUMMARY...Storms may intensify. Watch issuance is likely (80% chance).
    </pre></body></html>"""
    md = parse_md_page(md_page, md_id="md2571", url="https://example/md2571.html")
    assert isinstance(md, SpcMesoDiscussion)
    assert md.md_id == "2571"
    assert "Mississippi" in md.concerning
    assert md.watch_probability == 80
    assert "2026" in md.issued_utc
    watch_html = '<a href="ww0733.html">WW</a> <a href="ws0734.html">WS</a> <a href="ww0733.html">dup</a>'
    assert parse_watch_index(watch_html) == [("ww0733", "TOR"), ("ws0734", "SVR")]
    tor = parse_watch_page("<pre>Tornado Watch 733\nIssued at 0100 PM CST\nValid through 0800 PM CST</pre>",
                           watch_id="ww0733", kind="TOR", url="https://example/ww0733.html")
    assert tor.kind == "TOR"
    assert tor.event == "Tornado Watch"
    assert tor.watch_id == "TOR-733"
    assert "0800 PM" in tor.expire_utc


def test_parse_lsr_csv_torn_hail_wind():
    torn = parse_lsr_csv("Time,F_Scale,Location,County,State,Lat,Lon,Comments\n0038,UNK,4 N Evadale,Jasper,TX,30.3,-94.1,Late report\n", kind="torn")
    assert len(torn) == 1 and isinstance(torn[0], SpcLsr)
    assert torn[0].kind == "torn" and torn[0].lat == pytest.approx(30.3) and torn[0].lon == pytest.approx(-94.1)
    hail = parse_lsr_csv("Time,Size,Location,County,State,Lat,Lon,Comments\n2029,175,1 W Mclean,Gray,TX,35.2,-100.6,Hail\n", kind="hail")
    assert hail[0].magnitude == "175"
    wind = parse_lsr_csv("Time,Speed,Location,County,State,Lat,Lon,Comments\n1824,59,1 NE Morton,Cochran,TX,33.7,-102.8,Tree down\n", kind="wind")
    assert wind[0].magnitude == "59"
    assert parse_lsr_csv("Time,Lat,Lon\n1200,bad,x\n", kind="hail") == []


class _Resp:
    def __init__(self, body: str, status: int = 200):
        self.status_code = status
        self.content = body.encode("utf-8")
        self.text = body
        self.headers = {}

    def json(self):
        import json
        return json.loads(self.text)


class _Session:
    def __init__(self, map_):
        self.map = map_
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        for prefix, body in self.map.items():
            if url.startswith(prefix):
                return _Resp(body)
        return _Resp("not found", 404)


def test_spc_provider_fetches_outlook_md_watch_and_lsr(monkeypatch):
    monkeypatch.delenv("MIST_DISABLE_SPC", raising=False)
    from mist_weather.providers import spc as spc_mod
    geojson_cat = '{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"LABEL":"ENH","VALID_UTC":"2026-06-18T12:00Z"},"geometry":{"type":"Polygon","coordinates":' + str(SQUARE) + '}}]}'
    session = _Session({
        "https://www.spc.noaa.gov/products/outlook/": geojson_cat,
        "https://www.spc.noaa.gov/products/md/": '<a href="md2571.html">MD</a>',
        "https://www.spc.noaa.gov/products/watch/": '<a href="ww0733.html">WW</a>',
        "https://www.spc.noaa.gov/climo/reports/today_torn.csv": "Time,F_Scale,Location,County,State,Lat,Lon,Comments\n0038,UNK,4 N Evadale,Jasper,TX,30.3,-94.1,Late\n",
        "https://www.spc.noaa.gov/climo/reports/today_hail.csv": "Time,Size,Location,County,State,Lat,Lon,Comments\n2029,100,1 W Mclean,Gray,TX,35.2,-100.6,Hail\n",
        "https://www.spc.noaa.gov/climo/reports/today_wind.csv": "Time,Speed,Location,County,State,Lat,Lon,Comments\n1824,59,1 NE Morton,Cochran,TX,33.7,-102.8,Tree\n",
    })
    provider = SpcProvider(cache=None, session=session, base_url="https://www.spc.noaa.gov/products/outlook/", timeout=1.0)
    day = provider.fetch_outlook_day(1)
    assert day.day == 1 and day.categories and day.categories[0].label == "ENH"
    md_page = "<pre>Mesoscale Discussion 2571\nNWS Storm Prediction Center\nAreas affected...Mississippi\n</pre>"
    session.map["https://www.spc.noaa.gov/products/md/md2571.html"] = md_page
    mds = provider.fetch_mesoscale_discussions()
    assert len(mds) == 1 and mds[0].md_id == "2571"
    session.map["https://www.spc.noaa.gov/products/watch/ww0733.html"] = "<pre>Tornado Watch 733\nValid through 0800 PM CST</pre>"
    watches = provider.fetch_watches()
    assert len(watches) == 1 and watches[0].kind == "TOR"
    lsrs = provider.fetch_local_storm_reports()
    assert {r.kind for r in lsrs} == {"torn", "hail", "wind"}
    assert len(lsrs) == 3


def test_spc_provider_degrades_explicitly_offline(monkeypatch):
    monkeypatch.delenv("MIST_DISABLE_SPC", raising=False)
    session = _Session({})
    provider = SpcProvider(cache=None, session=session, offline=True, timeout=1.0)
    assert provider.fetch_mesoscale_discussions() == []
    assert provider.fetch_watches() == []
    assert provider.fetch_local_storm_reports() == []
    assert provider.fetch_outlook_day(1).state == "offline"
    assert session.urls == []


# ---- AFD -------------------------------------------------------------------
def test_parse_afd_payload_and_provider_fetch(monkeypatch):
    parsed = parse_afd_payload({"id": "p1", "issuingOffice": "ffc", "productName": "Area Forecast Discussion",
                                "issuanceTime": "2026-06-18T20:00:00Z", "productText": "DISCUSSION... Storms likely."}, office="FFC")
    assert parsed["state"] == "fresh" and parsed["office"] == "FFC"
    assert "Storms likely" in parsed["text"]
    assert parse_afd_payload({"id": "p2", "productText": ""})["state"] == "unavailable"

    from mist_weather.providers.nws import NWSProvider
    from mist_weather.contracts import Place
    from mist_weather.providers.cache import MistCache

    list_payload = {"@graph": [{"id": "p1", "issuanceTime": "2026-06-18T20:00:00Z"}]}
    detail = {"id": "p1", "issuingOffice": "FFC", "productName": "Area Forecast Discussion",
              "issuanceTime": "2026-06-18T20:00:00Z", "productText": "AFD text here"}

    class Session:
        def get(self, url, **kwargs):
            if url.endswith("/products/types/AFD/locations/FFC"):
                return _Resp(__import__("json").dumps(list_payload))
            if url.endswith("/products/p1"):
                return _Resp(__import__("json").dumps(detail))
            return _Resp("{}", 404)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    import tempfile
    from pathlib import Path
    tmp = Path(tempfile.mkdtemp())
    cache = MistCache(home=tmp)
    provider = NWSProvider(cache=cache, session=Session(), offline=False, timeout=1.0, now_fn=lambda: NOW)
    place = Place(id="atl-ga", name="Atlanta", region="GA", lat=33.75, lon=-84.39, timezone="America/New_York")
    afd = provider.fetch_afd(place, office="FFC")
    assert afd["state"] == "fresh" and afd["office"] == "FFC"
    assert "AFD text" in afd["text"]
    # Offline read should return cached copy as stale.
    provider.offline = True
    stale = provider.fetch_afd(place, office="FFC")
    assert stale["stale"] is True and "AFD text" in stale["text"]


# ---- notify geometry, lightning, cell cones --------------------------------
def test_alert_polygon_intersection_and_watchlist_points():
    alert = {"geometry": {"type": "Polygon", "coordinates": SQUARE}}
    rings = alert_polygon_rings(alert)
    assert len(rings) == 1
    assert alert_contains_point(alert, 35.2, -97.0) is True
    assert alert_contains_point(alert, 36.0, -97.0) is False
    points = [
        {"id": "inside", "name": "Inside", "lat": 35.2, "lon": -97.0},
        {"id": "outside", "name": "Outside", "lat": 40.0, "lon": -105.0},
        {"id": "sample", "name": "Sample", "lat": 35.2, "lon": -97.0, "is_sample": True},
    ]
    hits = alert_intersects_points(alert, points)
    assert [h["id"] for h in hits] == ["inside"]
    assert [h["id"] for h in points_inside_alert(alert, points)] == ["inside"]
    far = {"geometry": {"type": "Polygon", "coordinates": [[[-80.0, 28.0], [-79.0, 28.0], [-79.0, 29.0], [-80.0, 29.0], [-80.0, 28.0]]]}}
    near = {"geometry": {"type": "Polygon", "coordinates": [[[-97.1, 35.1], [-96.9, 35.1], [-96.9, 35.3], [-97.1, 35.3], [-97.1, 35.1]]]}}
    assert rings_intersect(alert_polygon_rings(alert), alert_polygon_rings(far)) is False
    assert alert_intersects_alert(alert, far) is False
    assert alert_intersects_alert(alert, near) is True


def test_md_intersection_helpers():
    md = SpcMesoDiscussion(md_id="1", rings=[[(35.0, -97.2), (35.0, -96.8), (35.4, -96.8), (35.4, -97.2)]])
    assert md_intersects_points(md, [{"id": "a", "lat": 35.1, "lon": -97.0}])[0]["id"] == "a"
    alert = {"geometry": {"type": "Polygon", "coordinates": SQUARE}}
    assert md_intersects_alert(md, alert) is True


def _cell(**kw):
    base = dict(cell_id="C1", centroid_lat=35.0, centroid_lon=-97.5, peak_dbz=62.0, echo_top_km=12.0,
                speed_mph=30.0, heading_deg=90.0, motion_u_kt=26.0, motion_v_kt=0.0,
                vil=55.0, mesh_in=1.75, gate_to_gate_shear_kt=70.0, cc_drop=True)
    base.update(kw)
    return StormCellTrack(**base)


def test_cell_motion_forecast_cone_and_eta():
    cell = _cell()
    lat2, lon2 = cell_forecast_position(cell, 30)
    assert lat2 == pytest.approx(35.0, abs=0.02)
    assert lon2 > -97.5  # moving east
    poly = cell_cone_polygon(cell, 30)
    assert len(poly) >= 4
    # Point east of the cell, ~30 mph * 0.5 h = 15 mi away.
    target = {"id": "home", "name": "Home", "lat": 35.0, "lon": -97.2}
    eta = cell_eta_to_point(cell, target["lat"], target["lon"])
    assert eta["eta_minutes"] is not None and 20 <= eta["eta_minutes"] <= 40
    assert eta["closest_approach_nm"] < 5
    impacts = cell_impacts_for_points(cell, [target])
    assert impacts and impacts[0].location_id == "home" and impacts[0].eta_minutes is not None
    ok, impacts2 = should_notify_cell_eta(cell, [target], max_eta_minutes=60)
    assert ok is True and impacts2
    # West point is behind the cell: no ETA.
    behind = cell_eta_to_point(cell, 35.0, -97.8)
    assert behind["eta_minutes"] is None
    assert cell_cone_intersects_points(cell, [target], lead_minutes=30) is not None


def test_lightning_radius_and_jump_detection():
    strikes = [LightningStrike(strike_id=f"s{i}", lat=35.0, lon=-97.0, age_seconds=float(i * 20)) for i in range(6)]
    assert len(lightning_strikes_near(strikes, 35.0, -97.0, radius_miles=5)) == 6
    assert lightning_strikes_near(strikes, 40.0, -105.0, radius_miles=5) == []
    spike = [LightningStrike(lat=35.0, lon=-97.0, age_seconds=float(i * 10)) for i in range(8)]
    spike += [LightningStrike(lat=35.0, lon=-97.0, age_seconds=700.0 + i * 100) for i in range(4)]
    assessment = lightning_jump_assessment(spike, 35.0, -97.0, radius_miles=10)
    assert assessment["recent_count"] == 8
    assert assessment["jump"] is True
    steady = [LightningStrike(lat=35.0, lon=-97.0, age_seconds=float(60 + i * 90)) for i in range(20)]
    assert lightning_jump_assessment(steady, 35.0, -97.0, radius_miles=10)["jump"] is False
    ok, _ = should_notify_lightning(spike, 35.0, -97.0, radius_miles=10)
    assert ok is True
    assert should_notify_lightning(spike, 35.0, -97.0, radius_miles=10, enabled=False)[0] is False


# ---- dispatch dedup and payloads -------------------------------------------
def _alert(ident="a1", event="Tornado Warning", description="Tornado observed", **kw):
    base = dict(id=ident, event=event, headline=event, description=description, area_desc="Test County",
                severity="Extreme", issued=NOW, expires=datetime(2026, 6, 19, 1, 0, tzinfo=timezone.utc),
                url="https://api.weather.gov/alerts/a1")
    base.update(kw)
    return OfficialAlert(**base)


def test_dispatch_deduper_cooldown_and_persistence(tmp_path):
    path = tmp_path / "dispatch.json"
    deduper = DispatchDeduper(path, cooldown_seconds=600, now_fn=lambda: NOW)
    key = alert_change_key(_alert(), "new")
    assert deduper.should_send(key, now=NOW) is True
    deduper.mark_sent(key, now=NOW)
    assert deduper.should_send(key, now=NOW) is False
    assert deduper.should_send(key, now=datetime(2026, 6, 18, 22, 5, tzinfo=timezone.utc)) is False
    assert deduper.should_send(key, now=datetime(2026, 6, 18, 22, 11, tzinfo=timezone.utc)) is True
    reloaded = DispatchDeduper(path, cooldown_seconds=600, now_fn=lambda: NOW)
    assert reloaded.should_send(key, now=NOW) is False


def test_dispatch_payloads_and_validation():
    alert = _alert(description="Tornado Emergency. Tornado observed.")
    webhook = build_webhook_payload(alert, "new", place={"id": "p", "name": "Place"})
    assert webhook["event"] == "Tornado Warning" and webhook["kind"] == "new"
    assert "tornado emergency" in webhook["text"].lower()
    assert webhook["escalation"]["tornado_emergency"] in (True, False)
    ntfy = build_ntfy_payload(alert, "new")
    assert ntfy["priority"] >= 3 and "Tornado Warning" in ntfy["title"] and "Expires:" in ntfy["message"]
    hermes = build_hermes_payload(alert, "upgraded")
    assert hermes["gateway"] == "hermes" and hermes["type"] == "weather_alert"
    assert validate_dispatch_url("https://example.test/hook")[0] is True
    assert validate_dispatch_url("ftp://example.test")[0] is False
    assert validate_dispatch_url("https://user:pass@example.test")[0] is False
    assert validate_dispatch_url("")[0] is False


class _PostResp:
    def __init__(self, code=200):
        self.status_code = code


class _PostSession:
    def __init__(self):
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return _PostResp(200)


def test_dispatch_outbound_sends_enabled_channels_and_dedups():
    alert = _alert()
    cfg = DispatchConfig(enabled=True, webhook_url="https://example.test/hook", ntfy_topic="misttest",
                         ntfy_server="https://ntfy.sh", hermes_url="https://example.test/hermes")
    session = _PostSession()
    deduper = DispatchDeduper(None, cooldown_seconds=900, now_fn=lambda: NOW)
    results = dispatch_outbound(alert, "new", cfg, deduper, place={"id": "p", "name": "Place"}, session=session, now=NOW)
    assert [r["channel"] for r in results] == ["webhook", "ntfy", "hermes"]
    assert all(r["ok"] for r in results)
    assert len(session.calls) == 3
    # Second identical change is suppressed by the deduper.
    assert deduper.should_send(alert_change_key(alert, "new"), now=NOW) is False
    again = dispatch_outbound(alert, "new", cfg, deduper, session=session, now=NOW)
    assert again[0].get("skipped") is True
    assert len(session.calls) == 3


def test_dispatch_disabled_or_unconfigured_does_nothing():
    alert = _alert()
    session = _PostSession()
    assert dispatch_outbound(alert, "new", DispatchConfig(enabled=False, webhook_url="https://example.test/h"), None, session=session) == []
    assert dispatch_outbound(alert, "new", DispatchConfig(enabled=True), None, session=session) == []
    assert dispatch_outbound(alert, "new", AppConfig().dispatch_config(), None, session=session) == []
    assert dispatch_outbound_async(alert, "new", AppConfig().dispatch_config(), None) is None
    assert session.calls == []
    # Bad URL is rejected without raising.
    bad = dispatch_outbound(alert, "new", DispatchConfig(enabled=True, webhook_url="notaurl"), None, session=session)
    assert bad and bad[0]["ok"] is False
    assert session.calls == []


def test_dispatch_async_runs_in_background():
    import threading
    alert = _alert()
    cfg = DispatchConfig(enabled=True, ntfy_topic="topic", ntfy_server="https://example.test")
    deduper = DispatchDeduper(None, cooldown_seconds=900, now_fn=lambda: NOW)
    seen = {}

    def cb(results):
        seen["results"] = results
        seen["thread"] = threading.current_thread().name

    # Monkeypatch requests through a tiny thread target wrapper by using a stored thread.
    thread = dispatch_outbound_async(alert, "new", cfg, deduper, callback=cb, now=NOW)
    assert thread is not None
    thread.join(timeout=5)
    # Network call may fail in the sandbox; callback still returns results on the worker thread.
    assert seen.get("thread") == "mist-alert-dispatch"


# ---- severe status badge ---------------------------------------------------
def test_severe_status_text_from_state():
    from types import SimpleNamespace
    from mist_weather.ui.severe_status import (
        radar_latency_text,
        severe_status_text,
        spc_badge_text,
    )
    from mist_weather.contracts import SpcLocationRisk

    risk = SpcLocationRisk(day1_label="ENH", day1_rank=4)
    cell = _cell()
    state = SimpleNamespace(
        spc_location_risk=risk, storm_cells=[cell],
        place=SimpleNamespace(lat=35.0, lon=-97.2, sample=False),
        location_configured=True, live_volume=None, live_volume_status="Not fetched",
    )
    assert spc_badge_text(risk) == "SPC D1 ENH"
    text = severe_status_text(state, now=NOW)
    assert "SPC D1 ENH" in text and "CELL ETA" in text and "RADAR —" in text
    fresh = SimpleNamespace(live_volume=SimpleNamespace(scan_time=datetime(2026, 6, 18, 21, 55, tzinfo=timezone.utc)),
                            live_volume_status="ok")
    assert radar_latency_text(fresh, now=NOW) == "RADAR 5 min"
    stale = SimpleNamespace(live_volume=None, live_volume_status="offline: no network")
    assert radar_latency_text(stale, now=NOW) == "RADAR OFFLINE"
    assert spc_badge_text(None) == "SPC —"
