"""Live NEXRAD Level II access from NOAA's public, keyless S3 mirror.

* ``find_latest_level2_key`` lists the S3 bucket with the ListObjectsV2 XML API
  and resolves the newest ``*_V06[.gz]`` scan for a station.
* ``fetch_latest_level2_file`` downloads and disk-caches that object.
* The decoder is pure Python (stdlib ``bz2``/``gzip``/``struct`` + numpy): it
  reads Archive II records, message 31 digital reflectivity and legacy message
  1 reflectivity, then splats radial gates onto the same ``DerivedVolume`` grid
  contract used by the historical replay pack and renderers.

Unknown space stays ``QUALITY_NONE``. Nothing is fabricated: clear-air,
maintenance or undecodable volumes raise ``LiveNexradDecodeError`` so the UI
can show a clear banner and offer the next-nearest radar site.
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import math
import os
import re
import struct
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote, urlencode

import numpy as np
import requests

from ..contracts import (
    QUALITY_GATE,
    QUALITY_NONE,
    DataProvenance,
    DerivedVolume,
    ChunkAssemblyState,
    LiveVolumeScan,
    RadarScan,
    RadarSite,
    RadarSweep,
)

S3_BUCKET_URL = "https://unidata-nexrad-level2.s3.amazonaws.com"
S3_LIST_URL = S3_BUCKET_URL + "/"
USER_AGENT = "MIST-weather/0.2 (Linux desktop weather workstation; live NEXRAD)"


class LiveNexradError(RuntimeError):
    """Network/index/download failure for live NEXRAD."""


class LiveNexradDecodeError(LiveNexradError):
    """A downloaded volume could not be decoded or has no usable reflectivity."""

    def __init__(self, message: str, *, kind: str = "decode_failed", station_id: str = ""):
        super().__init__(message)
        self.kind = kind          # clear_air | maintenance | decode_failed
        self.station_id = station_id


# ---------------------------------------------------------------------------
# S3 index lookup and download
# ---------------------------------------------------------------------------
def _scan_time_from_key(key: str, station_id: str) -> datetime | None:
    m = re.search(rf"{re.escape(station_id.upper())}(\d{{8}})_(\d{{6}})", key.upper())
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_s3_listing(xml_bytes: bytes) -> list[str]:
    # S3 ListObjectsV2 responses never need a DTD or entity declarations. Reject
    # them before parsing so a hostile/compromised response cannot trigger
    # entity-expansion memory or CPU exhaustion in ElementTree.
    upper = xml_bytes.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ET.ParseError("DTD and entity declarations are not allowed in S3 listings")
    root = ET.fromstring(xml_bytes)
    keys: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "Key" and elem.text:
            keys.append(elem.text)
    return keys


def find_latest_level2_key(
    station_id: str,
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 10.0,
) -> tuple[str, str, datetime]:
    """Resolve the newest live Level II key/URL/scan time for one station."""
    station = (station_id or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{4}", station):
        raise LiveNexradError(f"Invalid radar station ID: {station_id!r}")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    sess = session or requests
    errors: list[str] = []
    for back in range(3):
        day = (now - timedelta(days=back)).date()
        prefix = f"{day:%Y/%m/%d}/{station}/"
        url = S3_LIST_URL + "?" + urlencode({"list-type": "2", "prefix": prefix, "max-keys": "1000"})
        try:
            resp = sess.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        except Exception as exc:  # noqa: BLE001 - keep walking back, report if all fail
            errors.append(str(exc))
            continue
        code = getattr(resp, "status_code", 0)
        if code != 200:
            errors.append(f"HTTP {code}")
            continue
        try:
            keys = _parse_s3_listing(getattr(resp, "content", b""))
        except ET.ParseError as exc:
            errors.append(f"bad XML: {exc}")
            continue
        candidates: list[tuple[datetime, str]] = []
        for key in keys:
            upper = key.upper()
            if station not in upper:
                continue
            if not (upper.endswith("_V06") or upper.endswith("_V06.GZ")):
                continue
            scan_time = _scan_time_from_key(key, station)
            if scan_time is not None:
                candidates.append((scan_time, key))
        if candidates:
            scan_time, key = max(candidates, key=lambda item: (item[0], item[1]))
            url = S3_BUCKET_URL + "/" + quote(key, safe="/")
            return key, url, scan_time
    detail = ("; ".join(errors) if errors else "no V06 volume keys found in the last 3 UTC days")
    raise LiveNexradError(f"No live NEXRAD Level II data for {station}: {detail}")


def default_live_cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    env = os.environ.get("MIST_CACHE_DIR")
    if env:
        return Path(env) / "nexrad_live"
    return Path.home() / ".cache" / "mist-weather" / "nexrad_live"


def fetch_latest_level2_file(
    station_id: str,
    *,
    cache_dir: str | Path | None = None,
    session: Any = None,
    timeout: float = 20.0,
    now: datetime | None = None,
    max_cache_age_s: float | None = None,
) -> tuple[Path, str, str, datetime]:
    """Download (or reuse cached) latest Level II object. Returns path,key,url,scan_time."""
    key, url, scan_time = find_latest_level2_key(station_id, now=now, session=session, timeout=min(timeout, 10.0))
    root = default_live_cache_dir(cache_dir) / station_id.upper()
    root.mkdir(parents=True, exist_ok=True)
    name = key.rsplit("/", 1)[-1]
    path = root / name
    if path.exists() and path.stat().st_size > 0:
        if max_cache_age_s is None or (datetime.now(timezone.utc).timestamp() - path.stat().st_mtime) <= max_cache_age_s:
            return path, key, url, scan_time
    sess = session or requests
    try:
        resp = sess.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    except Exception as exc:  # noqa: BLE001
        raise LiveNexradError(f"Could not download {url}: {exc}") from exc
    code = getattr(resp, "status_code", 0)
    content = getattr(resp, "content", b"") or b""
    if code != 200 or not content:
        raise LiveNexradError(f"Could not download {url}: HTTP {code}")
    fd, tmp = tempfile.mkstemp(prefix=name + ".", dir=str(root))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    # Keep at most three recent volumes per station.
    try:
        files = sorted(root.glob("*_V06*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[3:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
    return path, key, url, scan_time


# ---------------------------------------------------------------------------
# Pure-Python Archive II / message decoding
# ---------------------------------------------------------------------------
def _decompress_archive(data: bytes) -> list[bytes]:
    """Return decompressed message buffers from common Level II containers."""
    if not data:
        return []
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except Exception as exc:  # noqa: BLE001
            raise LiveNexradDecodeError(f"gzip decompression failed: {exc}") from exc
    if data[:3] == b"BZh":
        try:
            return [bz2.decompress(data)]
        except Exception as exc:  # noqa: BLE001
            raise LiveNexradDecodeError(f"bzip2 decompression failed: {exc}") from exc
    if data[:4] == b"AR2V":
        payload = data[24:]
        buffers: list[bytes] = []
        pos = 0
        n = len(payload)
        while pos + 4 <= n:
            raw_size = int.from_bytes(payload[pos:pos + 4], "big")
            if raw_size <= 0:
                break
            # Archive II records: 4-byte big-endian length, then a bzip2 stream.
            # The length includes the 4-byte prefix in some writers and excludes
            # it in others; try both interpretations without consuming garbage.
            candidates: list[tuple[bytes, int]] = []
            if pos + 4 + raw_size <= n:
                candidates.append((payload[pos + 4:pos + 4 + raw_size], pos + 4 + raw_size))
            if raw_size >= 4 and pos + raw_size <= n:
                candidates.append((payload[pos + 4:pos + raw_size], pos + raw_size))
            decoded = None
            next_pos = None
            for blob, end in candidates:
                if not blob:
                    continue
                try:
                    decoded = bz2.decompress(blob)
                    next_pos = end
                    break
                except Exception:
                    continue
            if decoded is None:
                # Maybe the remainder is an uncompressed message stream.
                if payload[pos:pos + 12][3:4] in (b"\x01", b"\x1f") or payload[pos:pos + 4].isalnum():
                    buffers.append(payload[pos:])
                break
            buffers.append(decoded)
            pos = next_pos if next_pos is not None else n
        return buffers
    # Uncompressed message stream.
    return [data]


def _split_messages(buf: bytes) -> list[bytes]:
    """Split a decompressed stream into NEXRAD message buffers."""
    messages: list[bytes] = []
    pos = 0
    n = len(buf)
    while pos + 12 <= n:
        size_words = int.from_bytes(buf[pos:pos + 2], "big")
        mtype = buf[pos + 3]
        msg_len = size_words * 2
        if mtype not in (1, 5, 15, 18, 31) or msg_len < 32 or pos + msg_len > n:
            # Some streams use 2432-byte fixed records.
            if mtype in (1, 31) and pos + 2432 <= n:
                msg_len = 2432
            else:
                # Resynchronise at the next plausible 12-byte header.
                nxt = None
                for step in range(1, min(n - pos, 4096)):
                    p = pos + step
                    if p + 12 > n:
                        break
                    sz = int.from_bytes(buf[p:p + 2], "big") * 2
                    if buf[p + 3] in (1, 5, 15, 18, 31) and 32 <= sz <= 65535 and p + sz <= n:
                        nxt = p
                        break
                if nxt is None:
                    break
                pos = nxt
                continue
        messages.append(buf[pos:pos + msg_len])
        pos += msg_len
    return messages


def _msg_datetime(msg: bytes, fallback: datetime | None = None) -> datetime | None:
    try:
        days = int.from_bytes(msg[8:10], "big")
        millis = int.from_bytes(msg[10:12], "big")
        if days <= 0 or days > 80000:
            return fallback
        return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=days, milliseconds=millis)
    except Exception:
        return fallback


def _gate_spacing_km(spacing_byte: int, mtype: int) -> float:
    if mtype == 31:
        # Message 31 radial spacing: 1 = 0.25 km (super-res), 2 = 0.5 km, else 1 km.
        if spacing_byte == 1:
            return 0.25
        if spacing_byte == 2:
            return 0.5
        return 1.0
    # Legacy Message 1 spacing: 1 = 1 km, 2 = 2 km? super-res message 1 uses 0.25.
    if spacing_byte == 1:
        return 0.25
    if spacing_byte == 2:
        return 0.5
    return 1.0


PRODUCT_REFLECTIVITY = "reflectivity"
PRODUCT_VELOCITY = "velocity"
_PRODUCT_BLOCKS = {
    PRODUCT_REFLECTIVITY: (b"DREF", "reflectivity"),
    PRODUCT_VELOCITY: (b"DVEL", "velocity"),
}


def normalize_radar_product(product: Any) -> str:
    """Return ``reflectivity`` or ``velocity``; reject anything else."""
    text = str(product or PRODUCT_REFLECTIVITY).strip().lower()
    if text in {"reflectivity", "ref", "dbz"}:
        return PRODUCT_REFLECTIVITY
    if text in {"velocity", "vel", "base_velocity", "base velocity", "mps"}:
        return PRODUCT_VELOCITY
    raise ValueError(f"Unsupported radar product: {product!r} (use 'reflectivity' or 'velocity')")


def _decode_msg31(msg: bytes, product: str = PRODUCT_REFLECTIVITY) -> dict | None:
    """Decode one Message 31 radial for one product. Returns None if the block is absent.

    Layout (WSR-88D ICD / Archive II): 16-byte message header (12-byte common
    header + segment count/number), then the 32-byte Message 31 data header at
    offset 16, then ``num_data_blks`` 4-byte block pointers relative to offset
    16. Digital reflectivity uses the ``DREF`` block; digital base velocity
    uses the ``DVEL`` block. Both blocks share the same header layout:
    signature (+0), reserved (+4), gate count (+8, u16), first gate metres
    (+10, u16), gate width metres (+12, u16), word size (+19, u8), scale
    (+20, f32), offset (+24, f32), then gate data from +28 (8-bit or big-endian
    16-bit). Raw 0 = below threshold/missing and raw 1 = range folded.
    Reflectivity is calibrated to dBZ; velocity is calibrated to m/s.
    """
    if len(msg) < 48:
        return None
    try:
        product = normalize_radar_product(product)
    except ValueError:
        return None
    block_sig, value_key = _PRODUCT_BLOCKS[product]
    if len(msg) < 48:
        return None
    try:
        offset0 = 16
        azimuth = struct.unpack(">f", msg[offset0 + 12:offset0 + 16])[0]
        radial_status = msg[offset0 + 21]
        elevation = struct.unpack(">f", msg[offset0 + 24:offset0 + 28])[0]
        if not (math.isfinite(azimuth) and math.isfinite(elevation)):
            return None
        if not (-5.0 <= elevation <= 90.0):
            return None
        radial_spacing = msg[offset0 + 20]
        radial_length = int.from_bytes(msg[offset0 + 18:offset0 + 20], "big")
        block_count = int.from_bytes(msg[offset0 + 30:offset0 + 32], "big")
        # Block pointers follow the data header and are relative to offset0.
        ptr_pos = offset0 + 32
        pointers: list[int] = []
        for i in range(min(block_count, 64)):
            p = ptr_pos + i * 4
            if p + 4 > len(msg):
                break
            ptr = int.from_bytes(msg[p:p + 4], "big")
            if ptr:
                pointers.append(ptr)
        values: np.ndarray | None = None
        gate_count = 0
        first_gate_km = 2.125
        gate_width_km = _gate_spacing_km(radial_spacing, 31)
        vcp_val: int | None = None
        for ptr in pointers:
            bstart = offset0 + ptr
            if bstart + 4 > len(msg):
                continue
            sig = msg[bstart:bstart + 4]
            if sig == b"RVOL" and bstart + 42 <= len(msg):
                try:
                    cand = int.from_bytes(msg[bstart + 40:bstart + 42], "big")
                    if 0 < cand < 1000:
                        vcp_val = cand
                except Exception:
                    pass
                continue
            if sig != block_sig or bstart + 28 > len(msg):
                continue
            gate_count = int.from_bytes(msg[bstart + 8:bstart + 10], "big")
            first_gate_m = int.from_bytes(msg[bstart + 10:bstart + 12], "big")
            gate_width_m = int.from_bytes(msg[bstart + 12:bstart + 14], "big")
            word_size = msg[bstart + 19]
            scale = struct.unpack(">f", msg[bstart + 20:bstart + 24])[0]
            offset = struct.unpack(">f", msg[bstart + 24:bstart + 28])[0]
            if not (math.isfinite(scale) and math.isfinite(offset)) or not scale:
                return None
            if word_size not in (8, 16):
                word_size = 8 if gate_count <= len(msg) - (bstart + 28) else 16
            start = bstart + 28
            avail = len(msg) - start
            if word_size == 8:
                count = min(gate_count, avail)
                raw = np.frombuffer(msg, dtype=np.uint8, count=count, offset=start).astype(np.float32)
            else:
                count = min(gate_count, avail // 2)
                raw = np.frombuffer(msg, dtype=">u2", count=count, offset=start).astype(np.float32)
            if count <= 0:
                continue
            valid = raw >= 2  # 0 = below threshold / missing, 1 = range folded
            scaled = (raw - float(offset)) / float(scale)
            if product == PRODUCT_VELOCITY:
                # Base velocity is Nyquist-limited; keep the calibrated m/s value
                # inside a generous physical range and mask below-threshold/folded gates.
                values = np.where(valid, np.clip(scaled, -100.0, 100.0), np.nan).astype(np.float32)
            else:
                values = np.where(valid, np.clip(scaled, -35.0, 95.0), np.nan).astype(np.float32)
            gate_count = count
            if first_gate_m > 0:
                first_gate_km = first_gate_m / 1000.0
            if gate_width_m > 0:
                gate_width_km = gate_width_m / 1000.0
            if not (math.isfinite(first_gate_km) and math.isfinite(gate_width_km)) or gate_width_km <= 0.0:
                return None
            break
        if values is None or not np.any(np.isfinite(values)):
            return None
        return {
            "azimuth": float(azimuth) % 360.0,
            "elevation": float(elevation),
            "gate_spacing_km": float(gate_width_km),
            "first_gate_km": float(first_gate_km),
            "gate_count": int(gate_count),
            value_key: values,
            "radial_status": int(radial_status),
            "vcp": vcp_val,
        }
    except (struct.error, ValueError, IndexError):
        return None


def _decode_msg1(msg: bytes) -> dict | None:
    """Decode a legacy Message 1 radial (DVIP reflectivity index)."""
    if len(msg) < 12 + 28 + 460:
        return None
    try:
        o = 12
        azimuth = struct.unpack(">f", msg[o + 12:o + 16])[0]
        radial_spacing = msg[o + 26]
        radial_length = int.from_bytes(msg[o + 27:o + 29], "big")
        # Message 1 data: 28-byte header then reflectivity 460 bytes (DVIP index).
        data = msg[12 + 28:12 + 28 + 460]
        if not data:
            return None
        raw = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
        # DVIP index is stored in the upper nibble; index 0 = below threshold.
        dvip = (raw.astype(np.int32) >> 4).astype(np.float32)
        dbz = -32.0 + 6.0 * dvip
        dbz = np.where(dvip > 0, np.clip(dbz, -32.0, 60.0), np.nan).astype(np.float32)
        if not np.any(np.isfinite(dbz)):
            return None
        return {
            "azimuth": float(azimuth) % 360.0,
            "elevation": 0.5,
            "gate_spacing_km": 1.0 if radial_spacing in (0, 1) else 0.5,
            "gate_count": 460,
            "reflectivity": dbz,
            "radial_status": 0,
        }
    except (struct.error, ValueError, IndexError):
        return None


def _parse_radials(data: bytes, product: str = PRODUCT_REFLECTIVITY) -> list[dict]:
    product = normalize_radar_product(product)
    radials: list[dict] = []
    for buf in _decompress_archive(data):
        for msg in _split_messages(buf):
            mtype = msg[3] if len(msg) > 3 else -1
            if mtype == 31:
                radial = _decode_msg31(msg, product)
            elif mtype == 1 and product == PRODUCT_REFLECTIVITY:
                radial = _decode_msg1(msg)
            else:
                radial = None
            if radial is not None:
                radial["message_time"] = _msg_datetime(msg)
                radials.append(radial)
    return radials


def _beam_height_km(slant_km: float, elevation_deg: float, site_elevation_m: float) -> float:
    """4/3-Earth beam-centre height in km MSL."""
    re = 6371.0 * 4.0 / 3.0
    elev = math.radians(elevation_deg)
    h = math.sqrt(max(0.0, slant_km * slant_km + re * re + 2.0 * slant_km * re * math.sin(elev))) - re
    return float(h + site_elevation_m / 1000.0)


def _radials_to_volume(
    radials: list[dict],
    *,
    station_id: str,
    site: RadarSite,
    scan_time: datetime,
    is_live: bool,
    station_name: str,
    source_key: str,
    source_url: str,
    max_range_km: float,
    nx: int,
    ny: int,
    nz: int,
    z_min_km: float,
    z_max_km: float,
    product: str = PRODUCT_REFLECTIVITY,
) -> LiveVolumeScan:
    product = normalize_radar_product(product)
    value_key = "velocity" if product == PRODUCT_VELOCITY else "reflectivity"
    product_label = "base velocity" if product == PRODUCT_VELOCITY else "reflectivity"
    units = "m/s" if product == PRODUCT_VELOCITY else "dBZ"
    lat0, lon0 = float(site.lat), float(site.lon)
    site_elev_m = float(site.elevation_m or 0.0)
    half_lat = min(4.0, max_range_km / 111.32)
    coslat = max(0.2, math.cos(math.radians(lat0)))
    half_lon = min(8.0, max_range_km / (111.32 * coslat))
    lat_min, lat_max = lat0 - half_lat, lat0 + half_lat
    lon_min, lon_max = lon0 - half_lon, lon0 + half_lon
    dx_km = max(0.25, (2.0 * max_range_km) / max(1, nx - 1))
    dy_km = dx_km
    dz_km = (z_max_km - z_min_km) / max(1, nz - 1)

    dbz = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    quality = np.zeros((nz, ny, nx), dtype=np.uint8)
    gate_az = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    gate_rng = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    gate_sw = np.full((nz, ny, nx), -1, dtype=np.int16)

    # Ignore malformed radials before sweep grouping so NaN/missing metadata
    # cannot create an empty group or poison the height/range math.
    valid_radials: list[dict] = []
    for radial in radials:
        try:
            elev_val = float(radial["elevation"])
            az_val = float(radial["azimuth"])
            gw_val = float(radial["gate_spacing_km"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(elev_val) and math.isfinite(az_val) and math.isfinite(gw_val)):
            continue
        if not (-5.0 <= elev_val <= 90.0) or gw_val <= 0.0:
            continue
        valid_radials.append(radial)
    radials = valid_radials
    if not radials:
        raise LiveNexradDecodeError(
            f"{station_id} volume has no usable {product_label} radials in coverage (clear air, maintenance or malformed data).",
            kind="product_unavailable" if product == PRODUCT_VELOCITY else "clear_air",
            station_id=station_id,
        )

    # Group radials into sweeps by rounded tilt (real elevation angles vary by
    # a few hundredths of a degree within one sweep).
    elev_keys = sorted({round(float(r["elevation"]), 1) for r in radials})
    sweep_index = {e: i for i, e in enumerate(elev_keys)}
    sweeps: list[RadarSweep] = []
    for key in elev_keys:
        group = [r for r in radials if round(float(r["elevation"]), 1) == key]
        sample = group[0]
        mean_elev = sum(float(r["elevation"]) for r in group) / max(1, len(group))
        gw = float(sample["gate_spacing_km"])
        fg = float(sample.get("first_gate_km", 2.125))
        sweeps.append(
            RadarSweep(
                index=sweep_index[key],
                elevation_deg=mean_elev,
                gate_width_km=gw,
                first_gate_km=fg,
                max_range_km=fg + gw * float(sample["gate_count"]),
            )
        )
    vcp_val = next((r.get("vcp") for r in radials if r.get("vcp") is not None), None)

    # Keep the strongest gate per voxel while splatting all radials.
    for radial in radials:
        az_deg = float(radial["azimuth"])
        elev = float(radial["elevation"])
        gw = float(radial["gate_spacing_km"])
        if not (math.isfinite(az_deg) and math.isfinite(elev) and math.isfinite(gw)) or gw <= 0.0:
            continue
        if not (-5.0 <= elev <= 90.0):
            continue
        az_deg %= 360.0
        if value_key not in radial:
            continue
        vals = np.asarray(radial.get(value_key), dtype=np.float32)
        if vals.ndim != 1 or vals.size == 0:
            continue
        si = sweep_index.get(round(elev, 1), 0)
        az_rad = math.radians(az_deg)
        # Vectorise over gates; gate 0 starts at the block's first_gate value.
        first_km = float(radial.get("first_gate_km", 2.125))
        if not math.isfinite(first_km) or first_km < 0.0:
            first_km = 2.125
        ranges = first_km + np.arange(len(vals), dtype=np.float32) * gw
        valid = np.isfinite(vals) & (ranges <= max_range_km + gw)
        if not np.any(valid):
            continue
        g_range = ranges[valid]
        g_val = vals[valid]
        ground = g_range * math.cos(math.radians(elev))
        dlat = ground * math.cos(az_rad) / 111.32
        dlon = ground * math.sin(az_rad) / (111.32 * coslat)
        glat = lat0 + dlat
        glon = lon0 + dlon
        gh = np.array([_beam_height_km(float(r), elev, site_elev_m) for r in g_range], dtype=np.float32)
        ix = np.rint((glon - lon_min) / (lon_max - lon_min) * (nx - 1)).astype(np.int32)
        iy = np.rint((glat - lat_min) / (lat_max - lat_min) * (ny - 1)).astype(np.int32)
        iz = np.rint((gh - z_min_km) / dz_km).astype(np.int32)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        if not np.any(ok):
            continue
        ix, iy, iz = ix[ok], iy[ok], iz[ok]
        g_val = g_val[ok]
        g_range = g_range[ok]
        # Equal-coordinate duplicates within one radial: keep the strongest
        # reflectivity gate; velocity keeps the gate nearest the radar but
        # the cross-radial write loop below decides where values collide.
        order = np.argsort(g_val)
        ix, iy, iz = ix[order], iy[order], iz[order]
        g_val, g_range = g_val[order], g_range[order]
        for x, y, z, v, r in zip(ix.tolist(), iy.tolist(), iz.tolist(), g_val.tolist(), g_range.tolist()):
            if product == PRODUCT_VELOCITY:
                # Velocity is not a "strongest echo" product: keep the first
                # measured gate that lands on a voxel (lowest tilt is processed
                # first) instead of letting the largest speed overwrite it.
                if quality[z, y, x] == QUALITY_GATE:
                    continue
            elif quality[z, y, x] == QUALITY_GATE and dbz[z, y, x] >= v:
                continue
            dbz[z, y, x] = v
            quality[z, y, x] = QUALITY_GATE
            gate_az[z, y, x] = az_deg
            gate_rng[z, y, x] = r
            gate_sw[z, y, x] = si

    if not np.any(quality == QUALITY_GATE):
        raise LiveNexradDecodeError(
            f"{station_id} volume has no {product_label} gates in coverage (clear air, maintenance or unsupported encoding).",
            kind="product_unavailable" if product == PRODUCT_VELOCITY else "clear_air",
            station_id=station_id,
        )

    # Column composite: strongest gate for reflectivity; lowest-level gate for
    # velocity so the map shows the value nearest the ground. Keep that gate's sweep.
    if product == PRODUCT_VELOCITY:
        gate_mask = quality == QUALITY_GATE
        has_gate = np.any(gate_mask, axis=0)
        best_z = np.where(has_gate, np.argmax(gate_mask, axis=0), 0)
    else:
        safe = np.where(quality == QUALITY_GATE, dbz, -np.inf)
        best_z = np.argmax(safe, axis=0)
        has_gate = np.any(quality == QUALITY_GATE, axis=0)
    comp = np.full((ny, nx), np.nan, dtype=np.float32)
    comp_q = np.zeros((ny, nx), dtype=np.uint8)
    comp_s = np.full((ny, nx), -1, dtype=np.int16)
    ys, xs = np.nonzero(has_gate)
    for y, x in zip(ys.tolist(), xs.tolist()):
        z = int(best_z[y, x])
        comp[y, x] = dbz[z, y, x]
        comp_q[y, x] = QUALITY_GATE
        comp_s[y, x] = gate_sw[z, y, x]

    if product == PRODUCT_VELOCITY:
        frame_id = (f"live-{station_id}-{scan_time:%Y%m%d%H%M%S}" if is_live
                    else f"archive-{station_id}-{scan_time:%Y%m%d%H%M%S}") + "-vel"
        provenance_product = "Super-resolution base velocity (digital, V06)"
        method = "pure-Python Level II DVEL radial gate splat onto regular lat/lon/height grid"
    else:
        frame_id = (f"live-{station_id}-{scan_time:%Y%m%d%H%M%S}" if is_live
                    else f"archive-{station_id}-{scan_time:%Y%m%d%H%M%S}")
        provenance_product = "Super-resolution reflectivity (digital, V06)"
        method = "pure-Python Level II radial gate splat onto regular lat/lon/height grid"
    scan = RadarScan(
        frame_id=frame_id,
        station=station_id,
        lat=lat0,
        lon=lon0,
        elevation_m=site_elev_m,
        scan_time=scan_time,
        volume_id=f"{station_id}-{scan_time:%Y%m%d%H%M%S}",
        product=product,
        mode="live" if is_live else "replay",
        sweeps=sweeps,
        source_ids=[source_key or frame_id],
        provenance=DataProvenance(
            source_id=source_key or source_url or frame_id,
            source="NOAA NEXRAD Level II (Unidata public S3 mirror)",
            product=provenance_product,
            coverage=f"{station_name or station_id} live volume, {max_range_km:.0f} km box",
            units=units,
            valid_time=scan_time,
            fetch_time=datetime.now(timezone.utc),
            mode="live" if is_live else "replay",
            url=source_url,
            attribution="NOAA NEXRAD Level II archive via Unidata public S3 mirror",
            notes="Pure-Python decoder; gate splat onto regular lat/lon/height grid; 4/3-Earth beam height.",
        ),
        vcp=vcp_val,
        is_live=is_live,
    )
    volume = DerivedVolume(
        scan=scan,
        frame_id=frame_id,
        lat_min=lat_min, lat_max=lat_max,
        lon_min=lon_min, lon_max=lon_max,
        z_min_km=z_min_km, z_max_km=z_max_km,
        nx=nx, ny=ny, nz=nz,
        dx_km=dx_km, dy_km=dy_km, dz_km=dz_km,
        dbz=dbz, quality=quality,
        gate_azimuth_deg=gate_az, gate_range_km=gate_rng, gate_sweep=gate_sw,
        composite_dbz=comp,         composite_quality=comp_q, composite_source_sweep=comp_s,
        method=method,
    )
    return LiveVolumeScan(
        volume=volume,
        station_id=station_id,
        vcp=vcp_val,
        scan_time=scan_time,
        is_live=is_live,
        site_name=station_name or station_id,
        source_key=source_key,
        source_url=source_url,
        is_fallback_composite=False,
        status="ok",
        detail=(f"{len(radials)} radials · {len(sweeps)} elevation sweeps · "
                f"{int(np.sum(quality == QUALITY_GATE))} measured voxels · {product} ({units})"),
    )


def decode_level2_bytes(
    data: bytes,
    station_id: str = "KTLX",
    *,
    site: RadarSite | None = None,
    is_live: bool = True,
    station_name: str = "",
    source_key: str = "",
    source_url: str = "",
    scan_time: datetime | None = None,
    now: datetime | None = None,
    max_range_km: float = 120.0,
    nx: int = 96,
    ny: int = 96,
    nz: int = 28,
    z_min_km: float = 0.5,
    z_max_km: float = 18.0,
    product: str = PRODUCT_REFLECTIVITY,
) -> LiveVolumeScan:
    """Decode raw Level II bytes into a LiveVolumeScan (or raise a typed error).

    ``product`` selects ``reflectivity`` (DREF, dBZ) or ``velocity`` (DVEL, m/s).
    A missing or empty product raises ``LiveNexradDecodeError``; the decoder
    never substitutes one product for another.
    """
    station = (station_id or "").strip().upper()
    try:
        product = normalize_radar_product(product)
    except ValueError as exc:
        raise LiveNexradDecodeError(str(exc), kind="unsupported_product", station_id=station) from exc
    product_label = "base velocity" if product == PRODUCT_VELOCITY else "reflectivity"
    site = site or RadarSite(station, station, 35.333, -97.278, 369.0, "OK")
    try:
        radials = _parse_radials(data, product)
    except LiveNexradDecodeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LiveNexradDecodeError(f"Could not decode {station} Level II volume: {exc}", station_id=station) from exc
    if not radials:
        raise LiveNexradDecodeError(
            f"{station} volume contained no supported {product_label} radials (clear air, maintenance or unsupported format).",
            kind="product_unavailable" if product == PRODUCT_VELOCITY else "clear_air",
            station_id=station,
        )
    # Scan time: prefer the requested/key time, else newest radial timestamp, else now.
    times = [r.get("message_time") for r in radials if r.get("message_time") is not None]
    final_time = scan_time or (max(times) if times else None) or now or datetime.now(timezone.utc)
    if final_time.tzinfo is None:
        final_time = final_time.replace(tzinfo=timezone.utc)
    return _radials_to_volume(
        radials,
        station_id=station,
        site=site,
        scan_time=final_time.astimezone(timezone.utc),
        is_live=is_live,
        station_name=station_name or site.name,
        source_key=source_key,
        source_url=source_url,
        max_range_km=max_range_km,
        nx=nx, ny=ny, nz=nz,
        z_min_km=z_min_km, z_max_km=z_max_km,
        product=product,
    )


def decode_level2_file(path: str | Path, station_id: str = "KTLX", **kwargs: Any) -> LiveVolumeScan:
    data = Path(path).read_bytes()
    return decode_level2_bytes(data, station_id, **kwargs)


def fetch_live_volume(
    station_id: str,
    *,
    cache_dir: str | Path | None = None,
    session: Any = None,
    timeout: float = 20.0,
    now: datetime | None = None,
    site: RadarSite | None = None,
    product: str = PRODUCT_REFLECTIVITY,
    **decode_kwargs: Any,
) -> LiveVolumeScan:
    """Fetch, cache and decode the latest live volume for a station and product."""
    product = normalize_radar_product(product)
    path, key, url, scan_time = fetch_latest_level2_file(
        station_id, cache_dir=cache_dir, session=session, timeout=timeout, now=now,
    )
    return decode_level2_file(
        path, station_id.upper(), site=site, is_live=True, source_key=key, source_url=url,
        scan_time=scan_time, product=product, **decode_kwargs,
    )


def make_test_volume(
    station_id: str = "KTLX",
    *,
    scan_time: datetime | None = None,
    is_live: bool = True,
    site: RadarSite | None = None,
    vcp: int | None = 212,
    nx: int = 56,
    ny: int = 56,
    nz: int = 20,
    max_range_km: float = 120.0,
    product: str = PRODUCT_REFLECTIVITY,
) -> LiveVolumeScan:
    """Build a deterministic synthetic volume using the live grid contract.

    Used by tests and offline UI injection; this is synthetic data and is only
    returned when a caller explicitly asks for it, never as a live fallback.
    With ``product="velocity"`` the synthetic storm has a realistic inbound /
    outbound velocity couplet (values in m/s, negative inbound west of the core).
    """
    product = normalize_radar_product(product)
    station = (station_id or "KTLX").strip().upper()
    site = site or RadarSite(station, station, 35.333, -97.278, 369.0, "OK")
    when = scan_time or datetime(2026, 6, 19, 12, 0, tzinfo=timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    radials: list[dict] = []
    gw = 1.0
    gate_count = int(max_range_km / gw)
    ranges = 2.125 + np.arange(gate_count, dtype=np.float32) * gw
    for elev in (0.5, 1.5, 2.4):
        for az in range(0, 360, 5):
            # A compact storm cell north-east of the radar plus weaker ring echo.
            d_az = ((az - 55.0 + 180.0) % 360.0) - 180.0
            dbz = np.full(gate_count, np.nan, dtype=np.float32)
            core = np.exp(-((ranges - 48.0) / 18.0) ** 2) * np.exp(-(d_az / 22.0) ** 2)
            ring = 0.35 * np.exp(-((ranges - 85.0) / 8.0) ** 2)
            val = -8.0 + 64.0 * core + 22.0 * ring - (elev - 0.5) * 5.0
            probe = np.exp(-((ranges - 48.0) / 18.0) ** 2) * np.exp(-(d_az / 22.0) ** 2)
            echo = (probe > 0.08) | (ring > 0.2)
            dbz[echo] = np.clip(val[echo], 5.0, 72.0).astype(np.float32)
            radial = {
                "azimuth": float(az % 360),
                "elevation": float(elev),
                "gate_spacing_km": gw,
                "gate_count": gate_count,
                "radial_status": 0,
                "message_time": when,
            }
            if product == PRODUCT_VELOCITY:
                # Inbound (negative) on the west side of the core, outbound
                # (positive) on the east side: a classic rotating mesocyclone.
                vel = np.full(gate_count, np.nan, dtype=np.float32)
                couplet = np.exp(-((ranges - 48.0) / 16.0) ** 2) * np.exp(-((d_az + 2.0) / 20.0) ** 2)
                sign = -np.tanh((d_az - 2.0) / 6.0)  # west (d_az<0) -> negative inbound
                v = 34.0 * couplet * sign - (elev - 0.5) * 1.5
                vel[echo] = np.clip(v[echo], -60.0, 60.0).astype(np.float32)
                radial["velocity"] = vel
            else:
                radial["reflectivity"] = dbz
            radials.append(radial)
    scan = _radials_to_volume(
        radials, station_id=station, site=site, scan_time=when, is_live=is_live,
        station_name=site.name, source_key=f"TEST-{station}-{when:%Y%m%d%H%M%S}",
        source_url="", max_range_km=max_range_km, nx=nx, ny=ny, nz=nz,
        z_min_km=0.5, z_max_km=18.0, product=product,
    )
    scan.vcp = vcp
    scan.volume.scan.vcp = vcp
    scan.detail = "synthetic test volume (not live data)"
    return scan


def next_nearest_site(
    current_station: str,
    lat: float,
    lon: float,
    sites: Iterable[RadarSite],
) -> RadarSite | None:
    """Return the closest candidate site other than the current one."""
    from .live_tiles import haversine_km

    cur = (current_station or "").upper()
    candidates = [s for s in sites if (s.station_id or "").upper() != cur]
    if not candidates:
        return None
    return min(candidates, key=lambda s: haversine_km(lat, lon, s.lat, s.lon))


__all__ = [
    "CHUNK_BUCKET",
    "CHUNK_BUCKET_URL",
    "CHUNK_S3_URI",
    "LiveChunkAssembler",
    "LiveNexradDecodeError",
    "LiveNexradError",
    "PRODUCT_REFLECTIVITY",
    "PRODUCT_VELOCITY",
    "S3_BUCKET_URL",
    "assemble_chunk_bytes",
    "chunk_kind_from_key",
    "decode_level2_bytes",
    "decode_level2_file",
    "fetch_chunk_volume",
    "fetch_latest_level2_file",
    "fetch_live_volume",
    "find_latest_chunk_prefix",
    "find_latest_level2_key",
    "list_chunk_keys",
    "make_test_volume",
    "next_nearest_site",
    "normalize_radar_product",
]


# ---------------------------------------------------------------------------
# v0.3.0: real-time chunks from s3://unidata-nexrad-level2-chunks/
# ---------------------------------------------------------------------------
CHUNK_BUCKET = "unidata-nexrad-level2-chunks"
CHUNK_BUCKET_URL = f"https://{CHUNK_BUCKET}.s3.amazonaws.com"
CHUNK_S3_URI = f"s3://{CHUNK_BUCKET}"
_CHUNK_KEY_RE = re.compile(
    r"(?P<station>[A-Z0-9]{4})(?P<date>\d{8})_(?P<time>\d{6})_(?P<kind>[SIE])(?P<index>\d*)"
)


def chunk_kind_from_key(key: str) -> str:
    """Return 'S', 'I' or 'E' for a chunk object key ('' when unknown)."""
    name = key.rsplit("/", 1)[-1].upper()
    if name.endswith("_E") or "_E" in name:
        return "E"
    m = _CHUNK_KEY_RE.search(name)
    return m.group("kind") if m else ""


def _chunk_scan_time(key: str) -> datetime | None:
    m = _CHUNK_KEY_RE.search(key.upper())
    if not m:
        return None
    try:
        return datetime.strptime(m.group("date") + m.group("time"), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def list_chunk_keys(
    prefix: str,
    *,
    session: Any = None,
    timeout: float = 10.0,
) -> list[str]:
    """List chunk keys under one S3 prefix (S, I* and E objects sorted by name)."""
    sess = session or requests
    url = CHUNK_BUCKET_URL + "/?" + urlencode({"list-type": "2", "prefix": prefix, "max-keys": "1000"})
    try:
        resp = sess.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    except Exception as exc:  # noqa: BLE001
        raise LiveNexradError(f"Chunk listing failed: {exc}") from exc
    code = getattr(resp, "status_code", 0)
    if code != 200:
        raise LiveNexradError(f"Chunk listing failed: HTTP {code}")
    try:
        keys = _parse_s3_listing(getattr(resp, "content", b"") or b"")
    except ET.ParseError as exc:
        raise LiveNexradError(f"Chunk listing was not valid XML: {exc}") from exc
    return sorted(k for k in keys if chunk_kind_from_key(k))


def find_latest_chunk_prefix(
    station_id: str,
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 10.0,
    hours: int = 6,
) -> tuple[str, datetime, list[str]]:
    """Resolve the newest real-time chunk scan for one station.

    Returns ``(prefix, scan_time, keys)`` where ``prefix`` is the shared object
    prefix (``YYYYMM/DD/STATION/STATIONYYYYMMDD_HHMMSS_``) and ``keys`` lists
    every S/I/E chunk of that scan. Walks back hour prefixes and then previous
    UTC days when needed.
    """
    station = (station_id or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{4}", station):
        raise LiveNexradError(f"Invalid radar station ID: {station_id!r}")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    sess = session or requests
    errors: list[str] = []
    seen_prefixes: set[str] = set()
    for back in range(0, max(1, int(hours)) + 1):
        stamp = now - timedelta(hours=back)
        for day_back in (0, 1):
            day = (stamp - timedelta(days=day_back)).date()
            prefix = f"{day:%Y%m/%d}/{station}/"
            if prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)
            try:
                keys = list_chunk_keys(prefix, session=sess, timeout=timeout)
            except LiveNexradError as exc:
                errors.append(str(exc))
                continue
            if not keys:
                continue
            groups: dict[str, list[str]] = {}
            for key in keys:
                m = _CHUNK_KEY_RE.search(key.upper())
                if not m:
                    continue
                scan_prefix = key.rsplit("_", 1)[0] + "_"
                if isinstance(scan_prefix, str):
                    groups.setdefault(scan_prefix, []).append(key)
            best: tuple[datetime, str, list[str]] | None = None
            for scan_prefix, group in groups.items():
                when = _chunk_scan_time(group[0])
                if when is None:
                    continue
                if best is None or when > best[0]:
                    order = {"S": 0, "I": 1, "E": 2}
                    group_sorted = sorted(
                        group,
                        key=lambda k: (
                            order.get(chunk_kind_from_key(k), 9),
                            int(_CHUNK_KEY_RE.search(k.upper()).group("index") or 0),  # type: ignore[union-attr]
                            k,
                        ),
                    )
                    best = (when, scan_prefix, group_sorted)
            if best is not None:
                return best[1], best[0], best[2]
    detail = "; ".join(errors[:3]) if errors else "no real-time chunk objects found"
    raise LiveNexradError(f"No live NEXRAD chunks for {station}: {detail}")


class LiveChunkAssembler:
    """Incremental in-memory assembly of one real-time chunk volume.

    Feed ``S`` (start/header), zero or more ``I`` (intermediate sweeps) and an
    optional ``E`` (end) chunk. Radials accumulate in memory; ``state`` tracks
    progress and whether the lowest tilt is ready so the UI can render it
    before the scan completes. ``snapshot()`` builds a ``LiveVolumeScan`` from
    whatever has arrived so far.
    """

    def __init__(
        self,
        station_id: str = "KTLX",
        *,
        volume_id: str = "",
        scan_time: datetime | None = None,
        source_prefix: str = "",
        site: RadarSite | None = None,
        product: str = PRODUCT_REFLECTIVITY,
    ):
        self.station_id = (station_id or "KTLX").strip().upper()
        self.product = normalize_radar_product(product)
        self.site = site
        self.radials: list[dict] = []
        self.chunks_seen = 0
        self.sweeps: set[float] = set()
        self._chunk_keys: set[str] = set()
        self._seen_radials: set[tuple[float, float, str]] = set()
        self._lowest_elevation: float | None = None
        self._lowest_radials: set[tuple[float, float]] = set()
        self.state = ChunkAssemblyState(
            station_id=self.station_id,
            status="waiting",
            source_prefix=source_prefix,
            volume_id=volume_id,
            scan_time=scan_time,
            started_utc=datetime.now(timezone.utc),
            updated_utc=datetime.now(timezone.utc),
        )

    def _note_radials(self, radials: list[dict]) -> None:
        for radial in radials:
            try:
                elev = round(float(radial.get("elevation", 0.0)), 2)
                az = float(radial.get("azimuth", 0.0)) % 360.0
            except (TypeError, ValueError):
                continue
            if self._lowest_elevation is None or elev < self._lowest_elevation:
                self._lowest_elevation = elev
                self._lowest_radials = set()
            if elev == self._lowest_elevation:
                self._lowest_radials.add((elev, round(az, 1)))
            self.sweeps.add(elev)
        self.state.sweeps_received = len(self.sweeps)
        self.state.lowest_tilt_ready = len(self._lowest_radials) >= 180

    MAX_RADIALS = 40000

    def _reset_volume(self) -> None:
        """Drop accumulated radials for a newer real-time scan (rollover)."""
        self.radials.clear()
        self.sweeps.clear()
        self._seen_radials.clear()
        self._lowest_elevation = None
        self._lowest_radials = set()
        self.chunks_seen = 0
        self.state.status = "waiting"
        self.state.complete = False
        self.state.sweeps_received = 0
        self.state.lowest_tilt_ready = False
        self.state.chunks_seen = 0
        self.state.scan_time = None
        self.state.volume_id = ""
        self.state.detail = ""

    def ingest(self, key: str, data: bytes) -> bool:
        """Ingest one S/I/E chunk. Returns False when it was skipped."""
        kind = chunk_kind_from_key(key)
        if not kind or not data:
            return False
        if key in self._chunk_keys:
            return False
        stamp = _chunk_scan_time(key)
        if kind == "S" and stamp is not None and self.state.scan_time is not None:
            if stamp > self.state.scan_time:
                # A newer scan started: reset so radials from two volumes never mix.
                self._reset_volume()
            elif stamp < self.state.scan_time and self.radials:
                # Late chunk from an older scan: ignore it.
                return False
        self._chunk_keys.add(key)
        self.chunks_seen += 1
        if kind == "S":
            if self.state.started_utc is None:
                self.state.started_utc = datetime.now(timezone.utc)
            if stamp is not None and self.state.scan_time is None:
                self.state.scan_time = stamp
            if not self.state.volume_id and stamp is not None:
                self.state.volume_id = f"{self.station_id}-{stamp:%Y%m%d%H%M%S}"
            self.state.status = "assembling"
        elif kind == "E":
            self.state.complete = True
        try:
            radials = _parse_radials(bytes(data), self.product)
        except LiveNexradDecodeError:
            radials = []
        if radials:
            fresh: list[dict] = []
            for radial in radials:
                try:
                    elev = round(float(radial.get("elevation", 0.0)), 2)
                    az = round(float(radial.get("azimuth", 0.0)) % 360.0, 1)
                except (TypeError, ValueError, AttributeError):
                    continue
                marker = str(radial.get("message_time"))
                dedupe_key = (elev, az, marker)
                if dedupe_key in self._seen_radials:
                    continue
                if len(self.radials) + len(fresh) >= self.MAX_RADIALS:
                    break
                self._seen_radials.add(dedupe_key)
                fresh.append(radial)
            if fresh:
                self.radials.extend(fresh)
                self._note_radials(fresh)
        if not self.radials and kind != "E":
            self.state.status = "waiting"
        elif not self.state.complete:
            self.state.status = "assembling"
        elif self.state.complete:
            self.state.status = "complete"
        self.state.chunks_seen = self.chunks_seen
        self.state.updated_utc = datetime.now(timezone.utc)
        if self.radials:
            times = [r.get("message_time") for r in self.radials if r.get("message_time") is not None]
            if times and self.state.scan_time is None:
                self.state.scan_time = max(times)
        self.state.detail = (
            f"{self.state.chunks_seen} chunks · {self.state.sweeps_received} sweeps · "
            f"{len(self.radials)} radials"
        )
        return True

    def snapshot(
        self,
        *,
        max_range_km: float = 120.0,
        nx: int = 96,
        ny: int = 96,
        nz: int = 28,
        z_min_km: float = 0.5,
        z_max_km: float = 18.0,
    ) -> LiveVolumeScan | None:
        """Build a volume from the radials received so far (None if none yet)."""
        if not self.radials:
            return None
        station = self.station_id
        site = self.site or RadarSite(station, station, 35.333, -97.278, 369.0, "OK")
        when = self.state.scan_time or datetime.now(timezone.utc)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        try:
            return _radials_to_volume(
                list(self.radials), station_id=station, site=site, scan_time=when,
                is_live=True, station_name=site.name, source_key=self.state.volume_id,
                source_url="", max_range_km=max_range_km, nx=nx, ny=ny, nz=nz,
                z_min_km=z_min_km, z_max_km=z_max_km, product=self.product,
            )
        except LiveNexradDecodeError:
            return None


def assemble_chunk_bytes(
    station_id: str,
    chunks: Iterable[tuple[str, bytes]],
    *,
    scan_time: datetime | None = None,
    source_prefix: str = "",
    site: RadarSite | None = None,
    product: str = PRODUCT_REFLECTIVITY,
    on_chunk: Any = None,
    **decode_kwargs: Any,
) -> LiveVolumeScan:
    """Assemble S/I/E chunk objects in order and decode the final volume.

    ``on_chunk`` (optional) is called as ``on_chunk(state, volume_or_none)``
    after every chunk so callers can render the lowest tilt early. Raises
    ``LiveNexradDecodeError`` when no product radials arrived.
    """
    product = normalize_radar_product(product)
    assembler = LiveChunkAssembler(
        station_id, scan_time=scan_time, source_prefix=source_prefix,
        site=site, product=product,
    )
    order = {"S": 0, "I": 1, "E": 2}
    seen_keys: set[str] = set()
    unique_chunks: list[tuple[str, bytes]] = []
    for item in chunks:
        key = str(item[0])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_chunks.append((key, item[1]))
    items = sorted(
        unique_chunks,
        key=lambda item: (
            order.get(chunk_kind_from_key(item[0]), 9),
            int(_CHUNK_KEY_RE.search(item[0].upper()).group("index") or 0)  # type: ignore[union-attr]
            if _CHUNK_KEY_RE.search(item[0].upper()) else 0,
            item[0],
        ),
    )
    for key, data in items:
        assembler.ingest(key, data)
        if on_chunk is not None:
            on_chunk(assembler.state, assembler.snapshot(**decode_kwargs) if assembler.radials else None)
    final = assembler.snapshot(**decode_kwargs)
    if final is None:
        raise LiveNexradDecodeError(
            f"{assembler.station_id} real-time chunks contained no usable {product} radials.",
            kind="product_unavailable" if product == PRODUCT_VELOCITY else "clear_air",
            station_id=assembler.station_id,
        )
    if assembler.state.scan_time is not None:
        final.scan_time = assembler.state.scan_time
    return final


def fetch_chunk_volume(
    station_id: str,
    *,
    session: Any = None,
    now: datetime | None = None,
    timeout: float = 10.0,
    cache_dir: str | Path | None = None,
    site: RadarSite | None = None,
    product: str = PRODUCT_REFLECTIVITY,
    on_chunk: Any = None,
    follow_end: bool = True,
    max_wait_seconds: float = 90.0,
    **decode_kwargs: Any,
) -> LiveVolumeScan:
    """Download and assemble the newest real-time chunk scan for a station.

    Chunks are cached by key on disk (bounded to three volumes per station).
    With ``follow_end=True`` the function keeps polling for new I/E chunks
    until the E chunk arrives or ``max_wait_seconds`` passes, calling
    ``on_chunk(state, volume)`` after every chunk so the lowest tilt can be
    shown within seconds. Network work stays off the caller's thread when the
    caller runs this in a worker.
    """
    import time as _time

    prefix, scan_time, keys = find_latest_chunk_prefix(
        station_id, now=now, session=session, timeout=min(timeout, 10.0),
    )
    root = default_live_cache_dir(cache_dir) / station_id.upper() / "chunks" / prefix.rsplit("/", 1)[-1]
    root.mkdir(parents=True, exist_ok=True)
    sess = session or requests
    assembler = LiveChunkAssembler(station_id, scan_time=scan_time, source_prefix=prefix, site=site, product=product)
    seen: set[str] = set()
    started = _time.monotonic()
    final_keys = list(keys)
    while True:
        for key in final_keys:
            if key in seen:
                continue
            cache_path = root / key.rsplit("/", 1)[-1]
            data = b""
            if cache_path.exists():
                try:
                    data = cache_path.read_bytes()
                except OSError:
                    data = b""
            if not data:
                url = CHUNK_BUCKET_URL + "/" + quote(key, safe="/")
                try:
                    resp = sess.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
                except Exception as exc:  # noqa: BLE001 - try again on next poll
                    assembler.state.detail = f"chunk download failed: {exc}"
                    continue
                if getattr(resp, "status_code", 0) != 200:
                    assembler.state.detail = f"chunk download failed: HTTP {getattr(resp, 'status_code', 0)}"
                    continue
                data = bytes(getattr(resp, "content", b"") or b"")
                if data:
                    fd, tmp = tempfile.mkstemp(prefix=cache_path.name + ".", dir=str(root))
                    try:
                        with os.fdopen(fd, "wb") as fh:
                            fh.write(data)
                            fh.flush()
                            os.fsync(fh.fileno())
                        os.replace(tmp, cache_path)
                    except OSError:
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
            if not data:
                # Leave the key unseen so the next poll retries a failed download.
                continue
            seen.add(key)
            if assembler.ingest(key, data) and on_chunk is not None:
                on_chunk(assembler.state, assembler.snapshot(**decode_kwargs) if assembler.radials else None)
        if assembler.state.complete or not follow_end or session is not None:
            break
        if _time.monotonic() - started >= max_wait_seconds:
            assembler.state.detail += " · timed out waiting for E chunk"
            break
        _time.sleep(min(2.0, max(0.2, timeout)))
        try:
            more = list_chunk_keys(prefix, session=sess, timeout=min(timeout, 10.0))
        except LiveNexradError:
            more = []
        new_keys = [k for k in more if k not in seen]
        if not new_keys:
            if assembler.state.complete:
                break
            continue
        final_keys = sorted(more)
    # Bound the chunk cache: keep at most three scan directories per station.
    try:
        scan_dirs = sorted(
            (p for p in (default_live_cache_dir(cache_dir) / station_id.upper() / "chunks").iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        for old in scan_dirs[3:]:
            for child in old.iterdir():
                child.unlink(missing_ok=True)
            old.rmdir()
    except OSError:
        pass
    final = assembler.snapshot(**decode_kwargs)
    if final is None:
        raise LiveNexradDecodeError(
            f"{assembler.station_id} real-time chunks contained no usable {product} radials.",
            kind="product_unavailable" if product == PRODUCT_VELOCITY else "clear_air",
            station_id=assembler.station_id,
        )
    if assembler.state.scan_time is not None:
        final.scan_time = assembler.state.scan_time
    return final
