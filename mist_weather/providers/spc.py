"""Keyless NOAA Storm Prediction Center convective outlook provider.

Fetches the official SPC GeoJSON outlook layers (categorical Day 1/2/3 and
Day 1 probabilistic tornado/hail/wind) from ``www.spc.noaa.gov``. Responses
are cached on disk with a short TTL; offline or failed refreshes fall back to
the cached copy when one exists, and otherwise return no polygons. Nothing in
this module fabricates risk data.

All polygons are stored as ``SpcOutlookPolygon`` with rings of ``(lat, lon)``
pairs to match the rest of MIST (GeoJSON uses ``[lon, lat]``).
"""
from __future__ import annotations

import csv
import html as _html
import io
import json
import math
import os
import re
import threading
from datetime import datetime
from typing import Any, Iterable

import requests

from ..contracts import (
    SpcLocationRisk,
    SpcLsr,
    SpcMesoDiscussion,
    SpcOutlookDay,
    SpcOutlookPolygon,
    SpcWatch,
)

SPC_BASE_URL = "https://www.spc.noaa.gov/products/outlook/"
SPC_MD_INDEX_URL = "https://www.spc.noaa.gov/products/md/"
SPC_WATCH_INDEX_URL = "https://www.spc.noaa.gov/products/watch/"
SPC_LSR_BASE_URL = "https://www.spc.noaa.gov/climo/reports/"
SPC_LSR_FILES: dict[str, str] = {
    "torn": "today_torn.csv",
    "hail": "today_hail.csv",
    "wind": "today_wind.csv",
}
SPC_MD_TTL = 5 * 60.0
SPC_WATCH_TTL = 5 * 60.0
SPC_LSR_TTL = 5 * 60.0
SPC_USER_AGENT = "MIST-weather/0.2 (Linux desktop weather workstation; SPC outlook)"
SPC_TIMEOUT = 8.0
SPC_TTL = 15 * 60.0
SPC_OFFLINE_ENV = "MIST_DISABLE_SPC"

SPC_FILES: dict[tuple[int, str], str] = {
    (1, "cat"): "day1otlk_cat.lyr.geojson",
    (1, "torn"): "day1otlk_torn.lyr.geojson",
    (1, "hail"): "day1otlk_hail.lyr.geojson",
    (1, "wind"): "day1otlk_wind.lyr.geojson",
    (2, "cat"): "day2otlk_cat.lyr.geojson",
    (3, "cat"): "day3otlk_cat.lyr.geojson",
}
SPC_PRODUCTS = ("cat", "torn", "hail", "wind")
SPC_DAYS = (1, 2, 3)

try:  # Palette lives in the frozen theme module; keep a safe fallback.
    from ..ui.theme import SPC_COLORS, SPC_RISK_RANK
except Exception:  # pragma: no cover - only if Qt is unavailable
    SPC_COLORS = {
        "TSTM": "#6ee7b7", "MRGL": "#22c55e", "SLGT": "#facc15",
        "ENH": "#fb923c", "MDT": "#ef4444", "HIGH": "#e879f9",
    }
    SPC_RISK_RANK = {"TSTM": 1, "MRGL": 2, "SLGT": 3, "ENH": 4, "MDT": 5, "HIGH": 6}

PROB_COLORS: dict[str, str] = {
    "torn": "#ef4444",
    "hail": "#22c55e",
    "wind": "#f59e0b",
}

_CAT_ALIASES: dict[str, str] = {
    "TSTM": "TSTM",
    "GENERAL THUNDER": "TSTM",
    "GENERAL THUNDERSTORM": "TSTM",
    "THUNDERSTORM": "TSTM",
    "MRGL": "MRGL",
    "MARGINAL": "MRGL",
    "SLGT": "SLGT",
    "SLIGHT": "SLGT",
    "ENH": "ENH",
    "ENHANCED": "ENH",
    "MDT": "MDT",
    "MODERATE": "MDT",
    "HIGH": "HIGH",
}
_CAT_BY_DN: dict[int, str] = {1: "TSTM", 2: "MRGL", 3: "SLGT", 4: "ENH", 5: "MDT", 6: "HIGH"}


class SpcError(Exception):
    """An SPC outlook request failed or returned data MIST cannot use."""


def env_disabled() -> bool:
    """True when SPC fetching is disabled by environment (tests/offline)."""
    return os.environ.get(SPC_OFFLINE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def spc_layer_url(day: int, product: str = "cat", *, base_url: str = SPC_BASE_URL) -> str:
    """Return the official GeoJSON URL for one SPC outlook layer."""
    key = (int(day), str(product).lower())
    filename = SPC_FILES.get(key)
    if filename is None:
        raise ValueError(f"Unsupported SPC outlook layer: day {day}, product {product!r}")
    base = base_url if base_url.endswith("/") else base_url + "/"
    return base + filename


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().rstrip("%")
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _cat_label(props: dict[str, Any]) -> str:
    blob = " ".join(
        str(props.get(key) or "") for key in ("LABEL", "CATEGORY", "RISK", "OUTLOOK", "LABEL2")
    ).upper()
    for token in re.findall(r"[A-Z]+", blob):
        if token in _CAT_ALIASES:
            return _CAT_ALIASES[token]
    for phrase in sorted((p for p in _CAT_ALIASES if " " in p or len(p) > 4), key=len, reverse=True):
        if phrase in blob:
            return _CAT_ALIASES[phrase]
    dn = _num(props.get("DN"))
    if dn is not None and int(round(dn)) in _CAT_BY_DN:
        return _CAT_BY_DN[int(round(dn))]
    return ""


def _prob_label_and_rank(props: dict[str, Any]) -> tuple[str, int]:
    raw_label = str(props.get("LABEL") or props.get("label") or "").strip().upper()
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", raw_label)
    if match:
        pct = float(match.group(1))
        return f"{int(round(pct))}%", int(round(pct))
    if raw_label in {"SIGN", "SIGNIFICANT", "SIGNIFICANT SEVERE"}:
        return "", 0
    dn = _num(props.get("DN"))
    if dn is not None:
        pct = dn * 100.0 if 0.0 < dn < 1.0 else dn
        rounded = int(round(pct))
        if rounded > 0:
            return f"{rounded}%", rounded
    if raw_label:
        digits = re.search(r"(\d+)", raw_label)
        if digits:
            pct = int(digits.group(1))
            return f"{pct}%", pct
        return raw_label, 0
    return "", 0


def _rings_from_geometry(geometry: Any) -> list[list[tuple[float, float]]]:
    """Convert GeoJSON Polygon/MultiPolygon geometry to (lat, lon) rings."""
    if not isinstance(geometry, dict):
        return []
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not isinstance(coords, list):
        return []
    if gtype == "Polygon":
        polygons = [coords]
    elif gtype == "MultiPolygon":
        polygons = coords
    else:
        return []
    rings: list[list[tuple[float, float]]] = []
    for polygon in polygons:
        if not isinstance(polygon, list):
            continue
        for ring in polygon:
            if not isinstance(ring, list) or len(ring) < 3:
                continue
            points: list[tuple[float, float]] = []
            try:
                for pos in ring:
                    lon, lat = float(pos[0]), float(pos[1])
                    if not (math.isfinite(lat) and math.isfinite(lon)):
                        raise ValueError("non-finite ring coordinate")
                    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                        raise ValueError("out-of-range ring coordinate")
                    points.append((lat, lon))
            except (TypeError, ValueError, IndexError):
                continue
            if len(points) >= 3:
                rings.append(points)
    return rings


def parse_spc_geojson(payload: Any, *, day: int = 1, product: str = "cat") -> list[SpcOutlookPolygon]:
    """Parse one SPC GeoJSON layer into polygons ordered lowest to highest risk."""
    if isinstance(payload, (bytes, bytearray)):
        try:
            payload = payload.decode("utf-8", errors="replace")
        except Exception:
            return []
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (TypeError, ValueError):
            return []
    if not isinstance(payload, dict):
        return []
    features = payload.get("features")
    if not isinstance(features, list):
        return []
    product = str(product or "cat").lower()
    try:
        day = int(day)
    except (TypeError, ValueError):
        day = 1
    out: list[SpcOutlookPolygon] = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        props = feature.get("properties")
        if not isinstance(props, dict):
            props = {}
        rings = _rings_from_geometry(feature.get("geometry"))
        if not rings:
            continue
        if product == "cat":
            label = _cat_label(props)
            rank = SPC_RISK_RANK.get(label, 0)
            if not label or rank <= 0:
                continue
            color = SPC_COLORS.get(label, "#6ee7b7")
        else:
            label, rank = _prob_label_and_rank(props)
            if not label or rank <= 0:
                continue
            color = PROB_COLORS.get(product, "#f59e0b")
        valid = str(props.get("VALID_UTC") or props.get("VALID") or props.get("ISSUE_UTC") or props.get("ISSUE") or "")
        expire = str(props.get("EXPIRE_UTC") or props.get("EXPIRE") or "")
        out.append(
            SpcOutlookPolygon(
                day=day,
                product=product,
                label=label,
                risk_rank=int(rank),
                stroke_hex=color,
                fill_hex=color,
                rings=rings,
                valid_utc=valid,
                expire_utc=expire,
            )
        )
    out.sort(key=lambda poly: (int(poly.risk_rank), str(poly.label)))
    return out


def point_in_rings(lat: float, lon: float, rings: Iterable[Iterable[tuple[float, float]]]) -> bool:
    """Ray-casting point-in-polygon test for (lat, lon) rings (even-odd rule)."""
    inside = False
    try:
        y = float(lat)
        x = float(lon)
    except (TypeError, ValueError):
        return False
    for ring in rings or []:
        pts = list(ring or [])
        if len(pts) < 3:
            continue
        j = len(pts) - 1
        for i in range(len(pts)):
            yi, xi = pts[i][0], pts[i][1]
            yj, xj = pts[j][0], pts[j][1]
            if (yi > y) != (yj > y):
                x_int = (xj - xi) * (y - yi) / (yj - yi) + xi
                if x < x_int:
                    inside = not inside
            j = i
    return inside


def location_risk(polygons: Iterable[SpcOutlookPolygon], lat: float, lon: float) -> SpcLocationRisk:
    """Evaluate the active SPC risk for a point from parsed outlook polygons."""
    day1_label: str | None = None
    day1_rank = 0
    day2_label: str | None = None
    day2_rank = 0
    prob_best: dict[str, tuple[int, str]] = {}
    for poly in polygons or []:
        if not point_in_rings(lat, lon, poly.rings):
            continue
        product = str(poly.product or "cat").lower()
        if product == "cat":
            if int(poly.day) == 1 and int(poly.risk_rank) >= day1_rank and poly.label:
                day1_label, day1_rank = poly.label, int(poly.risk_rank)
            elif int(poly.day) == 2 and int(poly.risk_rank) >= day2_rank and poly.label:
                day2_label, day2_rank = poly.label, int(poly.risk_rank)
        elif int(poly.day) == 1 and poly.label:
            current = prob_best.get(product)
            if current is None or int(poly.risk_rank) >= current[0]:
                prob_best[product] = (int(poly.risk_rank), poly.label)
    tags: list[str] = []
    for product in ("torn", "hail", "wind"):
        if product in prob_best:
            tags.append(f"{product.upper()} {prob_best[product][1]}")
    return SpcLocationRisk(
        day1_label=day1_label,
        day1_rank=int(day1_rank),
        day2_label=day2_label,
        active_prob_tags=tags,
    )


def filter_polygons_near(
    polygons: Iterable[SpcOutlookPolygon], lat: float, lon: float, *, margin_deg: float = 9.0
) -> list[SpcOutlookPolygon]:
    """Keep polygons whose bounding box is within ``margin_deg`` of the point."""
    out: list[SpcOutlookPolygon] = []
    for poly in polygons or []:
        lats = [p[0] for ring in poly.rings for p in ring]
        lons = [p[1] for ring in poly.rings for p in ring]
        if not lats:
            continue
        if (min(lats) - margin_deg <= lat <= max(lats) + margin_deg
                and min(lons) - margin_deg <= lon <= max(lons) + margin_deg):
            out.append(poly)
    return out


class SpcProvider:
    """Keyless SPC outlook fetcher with disk-cache TTL and stale fallback."""

    def __init__(
        self,
        cache: Any = None,
        *,
        session: Any = None,
        offline: bool = False,
        timeout: float = SPC_TIMEOUT,
        ttl: float = SPC_TTL,
        base_url: str = SPC_BASE_URL,
        now: datetime | None = None,
    ):
        self.cache = cache
        self.session = session
        self.offline = bool(offline)
        self.timeout = float(timeout)
        self.ttl = float(ttl)
        self.base_url = base_url
        self.now = now
        self.status: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    @property
    def disabled(self) -> bool:
        return env_disabled()

    def _record(self, key: str, info: dict[str, Any]) -> None:
        with self._lock:
            self.status[key] = info

    def _direct_fetch(self, url: str) -> bytes | None:
        sess = self.session if self.session is not None else requests
        try:
            resp = sess.get(
                url,
                timeout=self.timeout,
                headers={"User-Agent": SPC_USER_AGENT, "Accept": "application/geo+json, application/json"},
            )
        except Exception as exc:  # noqa: BLE001 - network failures are expected offline
            self._last_error = str(exc)
            return None
        status = int(getattr(resp, "status_code", 200))
        if not (200 <= status < 300):
            self._last_error = f"HTTP {status}"
            return None
        raw = getattr(resp, "content", None)
        if raw is None:
            text = getattr(resp, "text", "") or ""
            raw = text.encode("utf-8")
        return bytes(raw) if isinstance(raw, (bytes, bytearray)) else None

    def fetch_layer(
        self,
        day: int,
        product: str = "cat",
        *,
        offline: bool | None = None,
        now: datetime | None = None,
        ttl: float | None = None,
    ) -> list[SpcOutlookPolygon]:
        """Fetch and parse one SPC layer. Returns [] on failure; never raises."""
        day = int(day)
        product = str(product or "cat").lower()
        url = spc_layer_url(day, product, base_url=self.base_url)
        key = f"spc:{day}:{product}"
        off = self.offline if offline is None else bool(offline)
        if self.disabled:
            self._record(key, {"state": "disabled", "detail": "SPC disabled by environment",
                               "url": url, "count": 0, "fetched_at": None})
            return []
        if self.cache is not None:
            try:
                result = self.cache.cached_get(
                    key,
                    url,
                    ttl=self.ttl if ttl is None else float(ttl),
                    session=self.session,
                    offline=off,
                    headers={"User-Agent": SPC_USER_AGENT, "Accept": "application/geo+json, application/json"},
                    allow_stale=True,
                    now=now or self.now,
                    timeout=self.timeout,
                )
            except Exception as exc:  # noqa: BLE001
                self._record(key, {"state": "unavailable", "detail": str(exc), "url": url,
                                   "count": 0, "fetched_at": None})
                return []
            if not getattr(result, "ok", False):
                self._record(key, {
                    "state": "offline" if off else "unavailable",
                    "detail": getattr(result, "error", "") or "No SPC data available",
                    "url": url, "count": 0, "fetched_at": None,
                })
                return []
            body = result.body
            polygons = parse_spc_geojson(body, day=day, product=product)
            self._record(key, {
                "state": "stale" if getattr(result, "stale", False) else "ok",
                "detail": getattr(result, "error", "") or ("cached" if getattr(result, "from_cache", False) else "live"),
                "url": url,
                "count": len(polygons),
                "fetched_at": getattr(result, "fetched_at", None),
            })
            return polygons
        if off:
            self._record(key, {"state": "offline", "detail": "Offline mode and no cached SPC copy",
                               "url": url, "count": 0, "fetched_at": None})
            return []
        self._last_error = ""
        body = self._direct_fetch(url)
        if body is None:
            self._record(key, {"state": "unavailable", "detail": self._last_error or "SPC request failed",
                               "url": url, "count": 0, "fetched_at": None})
            return []
        polygons = parse_spc_geojson(body, day=day, product=product)
        self._record(key, {"state": "ok" if polygons else "empty", "detail": "live" if polygons else "no polygons returned",
                           "url": url, "count": len(polygons), "fetched_at": None})
        return polygons

    def fetch_outlook(
        self,
        *,
        day: int = 1,
        product: str = "cat",
        offline: bool | None = None,
    ) -> list[SpcOutlookPolygon]:
        """Convenience wrapper around :meth:`fetch_layer`."""
        return self.fetch_layer(day, product, offline=offline)

    def fetch_day1_bundle(self, *, offline: bool | None = None) -> dict[str, list[SpcOutlookPolygon]]:
        """Fetch Day 1 categorical plus probabilistic layers."""
        return {prod: self.fetch_layer(1, prod, offline=offline) for prod in SPC_PRODUCTS}

    def risk_for_location(self, polygons: Iterable[SpcOutlookPolygon], lat: float, lon: float) -> SpcLocationRisk:
        """Return the SPC risk summary for the given location."""
        return location_risk(polygons, lat, lon)

    def layer_status(self, day: int, product: str = "cat") -> dict[str, Any]:
        with self._lock:
            return dict(self.status.get(f"spc:{int(day)}:{str(product).lower()}", {}))

    # ---- Day 1-3 bundle, MDs, watches and LSRs -------------------------
    def _fetch_text(
        self, key: str, url: str, *, offline: bool | None = None,
        ttl: float = SPC_TTL, now: datetime | None = None,
    ) -> str | None:
        """Fetch text/HTML/CSV with cache TTL and stale fallback; None on failure."""
        off = self.offline if offline is None else bool(offline)
        if self.disabled:
            self._record(key, {"state": "disabled", "detail": "SPC disabled by environment",
                               "url": url, "count": 0, "fetched_at": None})
            return None
        if self.cache is not None:
            try:
                result = self.cache.cached_get(
                    key, url, ttl=ttl, session=self.session, offline=off,
                    headers={"User-Agent": SPC_USER_AGENT},
                    allow_stale=True, now=now or self.now, timeout=self.timeout,
                )
            except Exception as exc:  # noqa: BLE001
                self._record(key, {"state": "unavailable", "detail": str(exc), "url": url,
                                   "count": 0, "fetched_at": None})
                return None
            if not getattr(result, "ok", False):
                self._record(key, {"state": "offline" if off else "unavailable",
                                   "detail": getattr(result, "error", "") or "No SPC data",
                                   "url": url, "count": 0, "fetched_at": None})
                return None
            body = result.body
            text = body.decode("utf-8", errors="replace") if isinstance(body, (bytes, bytearray)) else str(body or "")
            self._record(key, {"state": "stale" if getattr(result, "stale", False) else "ok",
                               "detail": getattr(result, "error", "") or "cached", "url": url,
                               "count": 1, "fetched_at": getattr(result, "fetched_at", None)})
            return text
        if off:
            self._record(key, {"state": "offline", "detail": "Offline mode and no cached SPC copy",
                               "url": url, "count": 0, "fetched_at": None})
            return None
        self._last_error = ""
        body = self._direct_fetch(url)
        if body is None:
            self._record(key, {"state": "unavailable", "detail": self._last_error or "SPC request failed",
                               "url": url, "count": 0, "fetched_at": None})
            return None
        text = body.decode("utf-8", errors="replace")
        self._record(key, {"state": "ok", "detail": "live", "url": url, "count": 1, "fetched_at": None})
        return text

    def fetch_outlook_day(self, day: int = 1, *, offline: bool | None = None) -> SpcOutlookDay:
        """Fetch one complete SPC Day-N outlook (categorical + available probabilities)."""
        day = int(day)
        products = SPC_PRODUCTS if day == 1 else ("cat",)
        categories: list[SpcOutlookPolygon] = []
        probabilistic: list[SpcOutlookPolygon] = []
        ok_any = False
        for product in products:
            polys = self.fetch_layer(day, product, offline=offline)
            status = self.layer_status(day, product)
            if status.get("state") in {"ok", "stale"}:
                ok_any = True
            if product == "cat":
                categories.extend(polys)
            else:
                probabilistic.extend(polys)
        state = "ok" if ok_any else ("offline" if (self.offline if offline is None else offline) else "unavailable")
        valid = next((p.valid_utc for p in categories if p.valid_utc), "")
        return SpcOutlookDay(day=day, categories=categories, probabilistic=probabilistic,
                             valid_utc=valid, fetched_at=self.now, state=state)

    def fetch_all_outlooks(self, *, days: Iterable[int] = SPC_DAYS,
                           offline: bool | None = None) -> dict[int, SpcOutlookDay]:
        return {int(d): self.fetch_outlook_day(int(d), offline=offline) for d in days}

    def fetch_mesoscale_discussions(self, *, limit: int = 6,
                                    offline: bool | None = None) -> list[SpcMesoDiscussion]:
        """Fetch active SPC Mesoscale Discussions from the official index pages."""
        index = self._fetch_text("spc:md:index", SPC_MD_INDEX_URL, offline=offline, ttl=SPC_MD_TTL)
        if not index:
            return []
        ids = parse_md_index(index)[:max(1, int(limit))]
        out: list[SpcMesoDiscussion] = []
        for md_id in ids:
            url = f"{SPC_MD_INDEX_URL}{md_id.lower()}.html"
            text = self._fetch_text(f"spc:md:{md_id}", url, offline=offline, ttl=SPC_MD_TTL)
            if text:
                out.append(parse_md_page(text, md_id=md_id, url=url))
        return out

    def fetch_watches(self, *, limit: int = 12,
                      offline: bool | None = None) -> list[SpcWatch]:
        """Fetch active SPC watches (tornado and severe thunderstorm) from the index."""
        index = self._fetch_text("spc:watch:index", SPC_WATCH_INDEX_URL, offline=offline, ttl=SPC_WATCH_TTL)
        if not index:
            return []
        entries = parse_watch_index(index)[:max(1, int(limit))]
        out: list[SpcWatch] = []
        for watch_id, kind in entries:
            url = f"{SPC_WATCH_INDEX_URL}{watch_id.lower()}.html"
            text = self._fetch_text(f"spc:watch:{watch_id}", url, offline=offline, ttl=SPC_WATCH_TTL)
            if text:
                out.append(parse_watch_page(text, watch_id=watch_id, kind=kind, url=url))
        return out

    def fetch_local_storm_reports(self, *, offline: bool | None = None) -> list[SpcLsr]:
        """Fetch today's SPC Local Storm Reports (tornado, hail and wind CSV)."""
        reports: list[SpcLsr] = []
        for kind, filename in SPC_LSR_FILES.items():
            url = SPC_LSR_BASE_URL + filename
            text = self._fetch_text(f"spc:lsr:{kind}", url, offline=offline, ttl=SPC_LSR_TTL)
            if not text:
                continue
            reports.extend(parse_lsr_csv(text, kind=kind))
        reports.sort(key=lambda r: (r.time_utc, r.kind), reverse=True)
        return reports

    def fetch_severe_bundle(self, *, offline: bool | None = None) -> dict[str, Any]:
        """One convenience bundle of outlooks, MDs, watches and LSRs."""
        return {
            "outlooks": self.fetch_all_outlooks(offline=offline),
            "mds": self.fetch_mesoscale_discussions(offline=offline),
            "watches": self.fetch_watches(offline=offline),
            "lsrs": self.fetch_local_storm_reports(offline=offline),
        }


def _strip_html(text: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", text or "")
    cleaned = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</h[1-6]>", "\n", cleaned)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = _html.unescape(cleaned)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def parse_md_index(html_text: str) -> list[str]:
    """Extract active MD numbers (e.g. ``md2571``) from the SPC MD index page."""
    seen: set[str] = set()
    out: list[str] = []
    for match in re.finditer(r'href="[^"]*?(md\d{3,5})\.html"', html_text or "", re.IGNORECASE):
        ident = match.group(1).lower()
        if ident not in seen:
            seen.add(ident)
            out.append(ident)
    return out


def parse_md_page(html_text: str, *, md_id: str = "", url: str = "") -> SpcMesoDiscussion:
    """Parse one SPC Mesoscale Discussion HTML page into a summary."""
    text = _strip_html(html_text)
    lines = [ln for ln in text.splitlines() if ln]
    md_match = re.search(r"Mesoscale Discussion\s+(\d+)", text, re.IGNORECASE)
    ident = (md_match.group(1) if md_match else re.sub(r"\D", "", md_id))
    title = f"Mesoscale Discussion {ident}" if ident else "Mesoscale Discussion"
    concerning = ""
    concern_match = re.search(r"Concerning\.*\.*\s*([^\n]+)", text, re.IGNORECASE)
    if concern_match:
        concerning = concern_match.group(1).strip()
    area_match = re.search(r"Areas affected\.*\.*\s*([^\n]+)", text, re.IGNORECASE)
    if area_match:
        concerning = area_match.group(1).strip() or concerning
    if not concerning:
        lines = [ln for ln in text.splitlines() if ln]
        concerning = lines[3] if len(lines) > 3 and not lines[3].lower().startswith(("mesoscale", "nws")) else ""
    issued = ""
    issued_match = re.search(r"(\d{1,2}:?\d{2}\s+[AP]M\s+\w+\s+\w{3}\s+(?:\w{3}\s+)?\d{1,2}\s+\d{4})", text)
    if issued_match:
        issued = issued_match.group(1)
    prob_match = re.search(r"(\d{1,3})\s*%\s*(?:chance|probability)", text, re.IGNORECASE)
    return SpcMesoDiscussion(
        md_id=ident, title=title, concerning=concerning, issued_utc=issued, url=url,
        watch_probability=int(prob_match.group(1)) if prob_match else None,
    )


def parse_watch_index(html_text: str) -> list[tuple[str, str]]:
    """Extract active watch IDs and kind (``TOR``/``SVR``) from the SPC watch index."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for match in re.finditer(r'href="[^"]*?(w[ws]\d{4})\.html"', html_text or "", re.IGNORECASE):
        ident = match.group(1).lower()
        if ident in seen:
            continue
        seen.add(ident)
        kind = "TOR" if ident.startswith("ww") else "SVR"
        out.append((ident, kind))
    return out


def parse_watch_page(html_text: str, *, watch_id: str = "", kind: str = "", url: str = "") -> SpcWatch:
    """Parse one SPC watch HTML page into a watch summary."""
    text = _strip_html(html_text)
    num_match = re.search(r"Watch\s+(\d+)", text, re.IGNORECASE)
    num = num_match.group(1) if num_match else re.sub(r"\D", "", watch_id)
    kind_text = kind.upper() if kind else ("TOR" if str(watch_id).lower().startswith("ww") else "SVR")
    event = "Tornado Watch" if kind_text == "TOR" else "Severe Thunderstorm Watch"
    if "flash flood" in text.lower():
        event = "Flash Flood Watch"
        kind_text = "FFW"
    elif "tornado watch" in text.lower():
        kind_text = "TOR"
        event = "Tornado Watch"
    elif "severe thunderstorm watch" in text.lower():
        kind_text = "SVR"
        event = "Severe Thunderstorm Watch"
    expire = ""
    exp_match = re.search(r"Valid\s+(?:through|until)\s+([^\n]+)", text, re.IGNORECASE)
    if exp_match:
        expire = exp_match.group(1).strip()
    issued = ""
    issue_match = re.search(r"(?:Issued|Watch issuance)\s*(?:at|:)?\s*([^\n]+)", text, re.IGNORECASE)
    if issue_match:
        issued = issue_match.group(1).strip()
    return SpcWatch(watch_id=f"{kind_text}-{num}" if num else kind_text, event=event,
                    kind=kind_text, issued_utc=issued, expire_utc=expire, url=url)


def parse_lsr_csv(csv_text: str, *, kind: str = "other") -> list[SpcLsr]:
    """Parse one SPC local storm report CSV file into records."""
    kind_norm = str(kind or "other").lower()
    if kind_norm not in {"torn", "hail", "wind", "other"}:
        kind_norm = "other"
    out: list[SpcLsr] = []
    try:
        reader = csv.DictReader(io.StringIO(csv_text or ""))
        rows = list(reader)
    except (csv.Error, TypeError, ValueError):
        return []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        try:
            lat = float(str(row.get("Lat") or row.get("lat") or "").strip())
            lon = float(str(row.get("Lon") or row.get("lon") or "").strip())
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        mag = ""
        if kind_norm == "torn":
            mag = str(row.get("F_Scale") or "").strip()
        elif kind_norm == "hail":
            mag = str(row.get("Size") or "").strip()
        elif kind_norm == "wind":
            mag = str(row.get("Speed") or "").strip()
        remarks = str(row.get("Comments") or "").strip()
        city = str(row.get("Location") or "").strip()
        county = str(row.get("County") or "").strip()
        state = str(row.get("State") or "").strip()
        time_raw = str(row.get("Time") or "").strip()
        lsr_id = "-".join(p for p in (kind_norm, time_raw, city.replace(" ", "_"), state) if p) + f"-{idx}"
        out.append(SpcLsr(lsr_id=lsr_id, time_utc=time_raw, kind=kind_norm, magnitude=mag,
                          city=city, county=county, state=state, lat=lat, lon=lon,
                          remarks=remarks, source="SPC Local Storm Reports"))
    return out


def _lsr_tuples_text(lsrs: Iterable[SpcLsr]) -> list[str]:
    """Small helper for tests/docs: stable one-line descriptions."""
    return [f"{r.time_utc} {r.kind.upper()} {r.magnitude} {r.city}, {r.state}".strip() for r in lsrs or []]


__all__ = [
    "PROB_COLORS",
    "SPC_BASE_URL",
    "SPC_DAYS",
    "SPC_FILES",
    "SPC_LSR_BASE_URL",
    "SPC_LSR_FILES",
    "SPC_MD_INDEX_URL",
    "SPC_OFFLINE_ENV",
    "SPC_PRODUCTS",
    "SPC_TIMEOUT",
    "SPC_TTL",
    "SPC_USER_AGENT",
    "SPC_WATCH_INDEX_URL",
    "SpcError",
    "SpcProvider",
    "env_disabled",
    "filter_polygons_near",
    "location_risk",
    "parse_lsr_csv",
    "parse_md_index",
    "parse_md_page",
    "parse_spc_geojson",
    "parse_watch_index",
    "parse_watch_page",
    "point_in_rings",
    "spc_layer_url",
]
