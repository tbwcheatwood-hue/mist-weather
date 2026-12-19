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

import json
import os
import re
import threading
from datetime import datetime
from typing import Any, Iterable

import requests

from ..contracts import SpcLocationRisk, SpcOutlookPolygon

SPC_BASE_URL = "https://www.spc.noaa.gov/products/outlook/"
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
    day = int(day)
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


__all__ = [
    "PROB_COLORS",
    "SPC_BASE_URL",
    "SPC_DAYS",
    "SPC_FILES",
    "SPC_OFFLINE_ENV",
    "SPC_PRODUCTS",
    "SPC_TIMEOUT",
    "SPC_TTL",
    "SPC_USER_AGENT",
    "SpcError",
    "SpcProvider",
    "env_disabled",
    "filter_polygons_near",
    "location_risk",
    "parse_spc_geojson",
    "point_in_rings",
    "spc_layer_url",
]
