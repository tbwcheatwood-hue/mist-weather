"""GOES-19 satellite (ABI Band 13 Clean IR / Band 02 Visible) and GLM helpers.

All endpoints point at NOAA's public ``noaa-goes19`` S3 bucket. No API key is
needed. Listing uses the ListObjectsV2 XML API with DTD/entity rejection.
Decoding a NetCDF4 granule needs the optional ``netCDF4`` package; when it is
not installed the helpers raise ``SatelliteUnavailableError`` explicitly instead
of fabricating imagery. Tests inject a small ``decoder`` callable.

No network is touched at import or widget construction time.
"""
from __future__ import annotations

import gzip
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import quote, urlencode

import numpy as np
import requests

from ..contracts import LightningStrike, SatelliteLayerConfig

GOES19_BUCKET = "noaa-goes19"
GOES19_BUCKET_URL = "https://noaa-goes19.s3.amazonaws.com"
USER_AGENT = "MIST-weather/0.3 (Linux desktop weather workstation; GOES-19)"
ABI_PRODUCTS: dict[str, str] = {
    "ir": "ABI-L2-CMIPC",
    "vis": "ABI-L2-CMIPF",
    "glm": "GLM-L2-LCFA",
}
_GOES_KEY_RE = re.compile(
    r"^(?P<product>[A-Z0-9\-]+)/(?P<year>\d{4})/(?P<doy>\d{3})/(?P<hour>\d{2})/"
    r"(?P<name>.*_s(?P<start>\d{14})_e(?P<end>\d{14})_c(?P<created>\d{14}).*)$"
)


class SatelliteUnavailableError(RuntimeError):
    """GOES-19 data or a NetCDF decoder is unavailable."""

    def __init__(self, message: str, *, kind: str = "unavailable"):
        super().__init__(message)
        self.kind = kind


@dataclass
class GoesGranule:
    """One listed GOES-19 S3 object."""

    product: str
    bucket: str
    key: str
    url: str
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    layer: str = "ir"


@dataclass
class SatelliteOverlay:
    """Decoded raster overlay in geographic bounds."""

    layer: str = "ir"
    granule: GoesGranule | None = None
    rgba: Any = None                 # np.ndarray uint8 [h, w, 4]
    lat_min: float = 20.0
    lat_max: float = 55.0
    lon_min: float = -130.0
    lon_max: float = -60.0
    vmin: float = 0.0
    vmax: float = 1.0
    units: str = "K"
    detail: str = ""
    attribution: str = "NOAA GOES-19 (noaa-goes19)"


# ---------------------------------------------------------------------------
# S3 listing / fetching
# ---------------------------------------------------------------------------
def _parse_listing(xml_bytes: bytes) -> list[str]:
    upper = xml_bytes.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise SatelliteUnavailableError("GOES-19 listing contained a DTD", kind="parse")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise SatelliteUnavailableError(f"GOES-19 listing was not valid XML: {exc}", kind="parse") from exc
    keys: list[str] = []
    for elem in root.iter():
        if elem.tag.rsplit("}", 1)[-1] == "Key" and elem.text:
            keys.append(elem.text)
    return keys


def _doy_from_datetime(ts: datetime) -> tuple[int, int, int]:
    return ts.year, int(ts.strftime("%j")), ts.hour


def product_for_layer(layer: str, config: SatelliteLayerConfig | None = None) -> str:
    cfg = config or SatelliteLayerConfig()
    key = str(layer or "ir").strip().lower()
    if key in {"ir", "clean_ir", "band13", "band_13"}:
        return cfg.product_ir
    if key in {"vis", "visible", "band02", "band_2"}:
        return cfg.product_vis
    if key == "glm":
        return "GLM-L2-LCFA"
    raise SatelliteUnavailableError(f"Unknown GOES-19 layer: {layer!r}", kind="unknown_layer")


def list_goes19_keys(
    product: str,
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 10.0,
    hours: int = 2,
    bucket: str = GOES19_BUCKET,
) -> list[str]:
    """List recent GOES-19 keys for an ABI/GLM product (newest hours first)."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    sess = session or requests
    seen: list[str] = []
    errors: list[str] = []
    for back in range(max(1, int(hours)) + 1):
        stamp = now - timedelta(hours=back)
        year, doy, hour = _doy_from_datetime(stamp)
        prefix = f"{product}/{year}/{doy:03d}/{hour:02d}/"
        url = f"https://{bucket}.s3.amazonaws.com/?" + urlencode(
            {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        )
        try:
            resp = sess.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        except Exception as exc:  # noqa: BLE001 - try older hours
            errors.append(str(exc))
            continue
        if getattr(resp, "status_code", 0) != 200:
            errors.append(f"HTTP {getattr(resp, 'status_code', 0)}")
            continue
        try:
            keys = _parse_listing(getattr(resp, "content", b"") or b"")
        except SatelliteUnavailableError as exc:
            errors.append(str(exc))
            continue
        for key in keys:
            if key not in seen and key.startswith(product + "/") and key.endswith(".nc"):
                seen.append(key)
        if seen:
            break
    if not seen and errors:
        raise SatelliteUnavailableError("GOES-19 listing failed: " + "; ".join(errors[:3]), kind="network")
    return seen


def parse_goes_key(key: str) -> GoesGranule | None:
    """Parse an S3 key into scan start/end metadata."""
    m = _GOES_KEY_RE.match(key)
    if not m:
        return None
    try:
        start = datetime.strptime(m.group("start")[:13], "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
        end = datetime.strptime(m.group("end")[:13], "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        start = end = None
    product = m.group("product")
    layer = "ir" if "CMIPC" in product else ("vis" if "CMIPF" in product else ("glm" if "GLM" in product else "ir"))
    return GoesGranule(
        product=product, bucket=GOES19_BUCKET, key=key,
        url=GOES19_BUCKET_URL + "/" + quote(key, safe="/"),
        start_utc=start, end_utc=end, layer=layer,
    )


def find_latest_goes19_granule(
    layer: str = "ir",
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 10.0,
    config: SatelliteLayerConfig | None = None,
    hours: int = 2,
) -> GoesGranule:
    """Resolve the newest GOES-19 ABI/GLM granule for a layer."""
    cfg = config or SatelliteLayerConfig()
    product = product_for_layer(layer, cfg)
    keys = list_goes19_keys(product, now=now, session=session, timeout=timeout, hours=hours, bucket=cfg.bucket)
    parsed = [g for g in (parse_goes_key(k) for k in keys) if g is not None]
    if not parsed:
        raise SatelliteUnavailableError(f"No GOES-19 {product} granules found", kind="empty")
    parsed.sort(key=lambda g: (g.start_utc or datetime.min.replace(tzinfo=timezone.utc), g.key))
    return parsed[-1]


def fetch_goes19_granule(
    granule: GoesGranule,
    *,
    session: Any = None,
    timeout: float = 20.0,
) -> bytes:
    """Download one GOES-19 granule (gzip is decompressed)."""
    if not granule.url.startswith(GOES19_BUCKET_URL + "/"):
        raise SatelliteUnavailableError("Refusing non-GOES-19 URL", kind="url")
    sess = session or requests
    try:
        resp = sess.get(granule.url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    except Exception as exc:  # noqa: BLE001
        raise SatelliteUnavailableError(f"GOES-19 download failed: {exc}", kind="network") from exc
    if getattr(resp, "status_code", 0) != 200:
        raise SatelliteUnavailableError(
            f"GOES-19 download failed: HTTP {getattr(resp, 'status_code', 0)}", kind="network"
        )
    data = bytes(getattr(resp, "content", b"") or b"")
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except OSError as exc:
            raise SatelliteUnavailableError(f"GOES-19 gzip decode failed: {exc}", kind="decode") from exc
    return data


# ---------------------------------------------------------------------------
# ABI overlay decoding
# ---------------------------------------------------------------------------
def _netcdf4_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("netCDF4") is not None


def _default_abi_decoder(data: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode a GOES ABI L2 CMIP NetCDF4 file with the optional netCDF4 package."""
    if not _netcdf4_available():
        raise SatelliteUnavailableError(
            "GOES-19 ABI imagery needs the optional netCDF4 package; no decoder is "
            "installed, so satellite layers stay unavailable.",
            kind="decoder_missing",
        )
    import tempfile
    from pathlib import Path

    import netCDF4  # type: ignore

    fd, name = tempfile.mkstemp(suffix=".nc")
    try:
        with open(fd, "wb") as fh:
            fh.write(data)
        with netCDF4.Dataset(name) as ds:
            cmi = np.asarray(ds.variables["CMI"][:], dtype=np.float32)
            attrs = {k: getattr(ds.variables["CMI"], k) for k in getattr(ds.variables["CMI"], "ncattrs", lambda: [])()}
            meta: dict[str, Any] = {"attrs": attrs}
            for var in ("x", "y", "goes_imager_projection"):
                if var in ds.variables:
                    meta[var] = np.asarray(ds.variables[var][:])
            for attr in ("x_image_bounds", "y_image_bounds", "nominal_satellite_height"):
                if hasattr(ds, attr):
                    meta[attr] = getattr(ds, attr)
            return cmi, meta
    finally:
        try:
            Path(name).unlink(missing_ok=True)
        except OSError:
            pass


def _ir_colormap(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map Clean IR brightness temperature (K) to an RGBA image (cold = bright)."""
    finite = np.isfinite(values)
    safe = np.where(finite, values, vmin)
    norm = np.clip((safe - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
    # Simple meteorological IR ramp: warm -> dark gray, cold -> white/blue.
    r = np.clip(255.0 * (norm ** 0.55), 0, 255)
    g = np.clip(255.0 * (norm ** 0.7), 0, 255)
    b = np.clip(255.0 * (norm ** 0.9), 0, 255)
    alpha = np.where(finite, np.clip(255.0 * (0.25 + 0.75 * norm), 0, 255), 0)
    rgba = np.stack([r, g, b, alpha], axis=-1).astype(np.uint8)
    return rgba


def _vis_colormap(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    finite = np.isfinite(values)
    safe = np.where(finite, values, vmin)
    norm = np.clip((safe - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
    gray = (255.0 * norm).astype(np.uint8)
    alpha = np.where(finite, np.clip(255.0 * (0.2 + 0.8 * norm), 0, 255), 0).astype(np.uint8)
    return np.stack([gray, gray, gray, alpha], axis=-1).astype(np.uint8)


def decode_abi_overlay(
    data: bytes,
    *,
    layer: str = "ir",
    granule: GoesGranule | None = None,
    decoder: Callable[[bytes], tuple[np.ndarray, dict[str, Any]]] | None = None,
    max_size: int = 512,
) -> SatelliteOverlay:
    """Decode an ABI granule into an RGBA overlay array.

    ``decoder`` is injectable for tests (``bytes -> (values, meta)``). When no
    decoder and no optional NetCDF package exist, an explicit
    ``SatelliteUnavailableError`` is raised.
    """
    fn = decoder or _default_abi_decoder
    try:
        values, meta = fn(bytes(data))
    except SatelliteUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SatelliteUnavailableError(f"GOES-19 ABI decode failed: {exc}", kind="decode") from exc
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        raise SatelliteUnavailableError("GOES-19 ABI granule contained no 2D imagery", kind="decode")
    # Downsample to a bounded overlay size (stride sampling, no invented pixels).
    stride = max(1, int(np.ceil(max(arr.shape) / max(64, int(max_size)))))
    small = arr[::stride, ::stride]
    finite = small[np.isfinite(small)]
    if finite.size == 0:
        raise SatelliteUnavailableError("GOES-19 ABI granule contained no finite pixels", kind="decode")
    key = str(layer or "ir").lower()
    is_vis = key in {"vis", "visible", "band02", "band_2"}
    if is_vis:
        vmin, vmax = float(np.percentile(finite, 1)), float(np.percentile(finite, 99))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = 0.0, 1.0
        rgba = _vis_colormap(small, vmin, vmax)
        units = "reflectance"
    else:
        # Clean IR brightness temperature in K; cold cloud tops ~ 190-240 K.
        vmin, vmax = 190.0, 310.0
        rgba = _ir_colormap(small, vmin, vmax)
        units = "K"
    lat_bounds = meta.get("lat_bounds")
    lon_bounds = meta.get("lon_bounds")
    lat_min, lat_max = 20.0, 55.0
    lon_min, lon_max = -130.0, -60.0
    try:
        if isinstance(lat_bounds, (tuple, list)) and len(lat_bounds) == 2:
            a, b = float(lat_bounds[0]), float(lat_bounds[1])
            if np.isfinite(a) and np.isfinite(b) and a < b and -90.0 <= a and b <= 90.0:
                lat_min, lat_max = a, b
        if isinstance(lon_bounds, (tuple, list)) and len(lon_bounds) == 2:
            a, b = float(lon_bounds[0]), float(lon_bounds[1])
            if np.isfinite(a) and np.isfinite(b) and a < b and -180.0 <= a and b <= 180.0:
                lon_min, lon_max = a, b
    except (TypeError, ValueError):
        lat_min, lat_max = 20.0, 55.0
        lon_min, lon_max = -130.0, -60.0
    return SatelliteOverlay(
        layer="vis" if is_vis else "ir",
        granule=granule,
        rgba=rgba,
        lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max,
        vmin=vmin, vmax=vmax, units=units,
        detail=f"GOES-19 ABI {'Band 02 visible' if is_vis else 'Band 13 clean IR'} · {small.shape[0]}x{small.shape[1]} px",
    )


def fetch_satellite_overlay(
    layer: str = "ir",
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 20.0,
    config: SatelliteLayerConfig | None = None,
    decoder: Callable[[bytes], tuple[np.ndarray, dict[str, Any]]] | None = None,
) -> SatelliteOverlay:
    """List, download and decode the newest GOES-19 ABI overlay for a layer."""
    granule = find_latest_goes19_granule(layer, now=now, session=session, timeout=min(timeout, 10.0), config=config)
    data = fetch_goes19_granule(granule, session=session, timeout=timeout)
    return decode_abi_overlay(data, layer=layer, granule=granule, decoder=decoder)


# ---------------------------------------------------------------------------
# GLM lightning
# ---------------------------------------------------------------------------
def fetch_glm_granule(
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 20.0,
) -> tuple[GoesGranule, bytes]:
    """Download the newest GOES-19 GLM L2 LCFA granule."""
    granule = find_latest_goes19_granule("glm", now=now, session=session, timeout=min(timeout, 10.0))
    return granule, fetch_goes19_granule(granule, session=session, timeout=timeout)


def parse_glm_strikes(
    data: bytes,
    *,
    decoder: Callable[[bytes], tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> list[LightningStrike]:
    """Parse a GOES-19 GLM LCFA file into ``LightningStrike`` objects.

    ``decoder`` is injectable for tests and returns ``(lat, lon, epoch_seconds)``
    arrays. Without the optional netCDF4 package an explicit unavailable error
    is raised.
    """
    if decoder is not None:
        try:
            lat, lon, ts = decoder(bytes(data))
        except Exception as exc:  # noqa: BLE001
            raise SatelliteUnavailableError(f"GOES-19 GLM decode failed: {exc}", kind="decode") from exc
    elif _netcdf4_available():
        import tempfile
        from pathlib import Path

        import netCDF4  # type: ignore

        fd, name = tempfile.mkstemp(suffix=".nc")
        try:
            with open(fd, "wb") as fh:
                fh.write(data)
            with netCDF4.Dataset(name) as ds:
                lat = np.asarray(ds.variables["flash_lat"][:], dtype=np.float32).ravel()
                lon = np.asarray(ds.variables["flash_lon"][:], dtype=np.float32).ravel()
                tvar = ds.variables.get("flash_time_offset_of_first_event")
                base = getattr(ds, "flash_time_UTC", None)
                if tvar is not None and base is not None:
                    ts = float(base) + np.asarray(tvar[:], dtype=np.float64).ravel()
                else:
                    ts = np.zeros(lat.shape, dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            raise SatelliteUnavailableError(f"GOES-19 GLM decode failed: {exc}", kind="decode") from exc
        finally:
            try:
                Path(name).unlink(missing_ok=True)
            except OSError:
                pass
    else:
        raise SatelliteUnavailableError(
            "GOES-19 GLM lightning needs the optional netCDF4 package; no decoder is "
            "installed, so GLM ingestion stays unavailable.",
            kind="decoder_missing",
        )
    lat_a = np.asarray(lat, dtype=np.float32).ravel()
    lon_a = np.asarray(lon, dtype=np.float32).ravel()
    ts_a = np.asarray(ts, dtype=np.float64).ravel()
    n = min(lat_a.size, lon_a.size, ts_a.size)
    strikes: list[LightningStrike] = []
    for i in range(n):
        la, lo = float(lat_a[i]), float(lon_a[i])
        if not (np.isfinite(la) and np.isfinite(lo)):
            continue
        try:
            when = datetime.fromtimestamp(float(ts_a[i]), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            when = None
        strikes.append(
            LightningStrike(
                strike_id=f"glm-{granule_id(data)}-{i}",
                lat=la, lon=lo, timestamp_utc=when, age_seconds=0.0, is_replay=False,
            )
        )
    return strikes


def granule_id(data: bytes) -> str:
    """Stable short identifier for a raw GLM granule (for strike IDs)."""
    import hashlib

    return hashlib.sha1(bytes(data[:4096])).hexdigest()[:10]


def fetch_glm_strikes(
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 20.0,
    decoder: Callable[[bytes], tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> list[LightningStrike]:
    """Fetch and parse the newest GOES-19 GLM lightning strikes."""
    granule, data = fetch_glm_granule(now=now, session=session, timeout=timeout)
    strikes = parse_glm_strikes(data, decoder=decoder)
    ref = now or granule.end_utc or granule.start_utc
    if ref is not None and ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    if ref is not None:
        for strike in strikes:
            strike.age_seconds = max(0.0, (ref - (strike.timestamp_utc or ref)).total_seconds())
    return strikes


__all__ = [
    "ABI_PRODUCTS",
    "GOES19_BUCKET",
    "GOES19_BUCKET_URL",
    "GoesGranule",
    "SatelliteOverlay",
    "SatelliteUnavailableError",
    "decode_abi_overlay",
    "fetch_glm_granule",
    "fetch_glm_strikes",
    "fetch_goes19_granule",
    "fetch_satellite_overlay",
    "find_latest_goes19_granule",
    "list_goes19_keys",
    "parse_abi_overlay",
    "parse_glm_strikes",
    "parse_goes_key",
    "product_for_layer",
]


def parse_abi_overlay(data: bytes, **kwargs: Any) -> SatelliteOverlay:
    """Backward-friendly alias for ``decode_abi_overlay``."""
    return decode_abi_overlay(data, **kwargs)
