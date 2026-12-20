"""Historical NEXRAD Level II archive access from NOAA's public S3 mirror.

This is the optional "any past day" library for Storm Lab. It lists archive
volumes for one station and UTC date, then downloads and decodes a chosen
volume as a historical replay (``is_live=False``, mode ``replay``).

Only reflectivity is decoded for archived volumes. Nothing is fabricated: an
empty listing returns an empty list, and network/XML/decode failures raise the
typed :class:`LiveNexradError` / :class:`LiveNexradDecodeError` errors.
"""
from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import requests

from ..contracts import LiveVolumeScan, RadarSite
from .live_nexrad import (
    PRODUCT_REFLECTIVITY,
    S3_BUCKET_URL,
    S3_LIST_URL,
    USER_AGENT,
    LiveNexradDecodeError,
    LiveNexradError,
    _parse_s3_listing,
    _scan_time_from_key,
    decode_level2_file,
    default_live_cache_dir,
)

ARCHIVE_USER_AGENT = USER_AGENT.replace("live NEXRAD", "historical NEXRAD archive")
MAX_ARCHIVE_FILES = 3


@dataclass(frozen=True)
class ArchiveVolumeEntry:
    """One archived Level II volume found in the S3 bucket listing."""

    key: str
    url: str
    station_id: str
    scan_time: datetime
    product: str = PRODUCT_REFLECTIVITY

    @property
    def label(self) -> str:
        return self.scan_time.strftime("%Y-%m-%d %H:%M:%S UTC")


def archive_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Bounded cache directory for downloaded archive volumes."""
    if cache_dir is not None:
        return default_live_cache_dir(cache_dir) / "archive"
    env = os.environ.get("MIST_CACHE_DIR")
    if env:
        return Path(env) / "nexrad_archive"
    return Path.home() / ".cache" / "mist-weather" / "nexrad_archive"


def _clean_station(station_id: str) -> str:
    station = (station_id or "").strip().upper()
    if not station or len(station) != 4 or not station.isalnum():
        raise LiveNexradError(f"Invalid radar station ID: {station_id!r} (use 4 letters/digits, e.g. KTLX)")
    return station


def _clean_day(day: date | datetime | str) -> date:
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, date):
        return day
    try:
        return datetime.strptime(str(day).strip()[:10], "%Y-%m-%d").date()
    except ValueError as exc:
        raise LiveNexradError(f"Invalid archive date: {day!r} (use YYYY-MM-DD)") from exc


def _archive_key_ok(station: str, key: str) -> bool:
    """Accept only keys shaped ``YYYY/MM/DD/STATION/<station><time>_V06[.gz]``."""
    parts = key.split("/")
    if len(parts) != 5 or ".." in key or "\\" in key or not key:
        return False
    year, month, dom, key_station, name = parts
    if key_station.upper() != station:
        return False
    if not (len(year) == 4 and len(month) == 2 and len(dom) == 2 and year.isdigit()
            and month.isdigit() and dom.isdigit()):
        return False
    upper = name.upper()
    if not upper.startswith(station) or not (upper.endswith("_V06") or upper.endswith("_V06.GZ")):
        return False
    return _scan_time_from_key(key, station) is not None


def list_archive_volumes(
    station_id: str,
    day: date | datetime | str,
    *,
    session: Any = None,
    timeout: float = 10.0,
) -> list[ArchiveVolumeEntry]:
    """List archived Level II volumes for one station and UTC day, oldest first."""
    station = _clean_station(station_id)
    target = _clean_day(day)
    prefix = f"{target:%Y/%m/%d}/{station}/"
    url = S3_LIST_URL + "?" + urlencode({"list-type": "2", "prefix": prefix, "max-keys": "1000"})
    sess = session or requests
    try:
        resp = sess.get(url, timeout=timeout, headers={"User-Agent": ARCHIVE_USER_AGENT})
    except Exception as exc:  # noqa: BLE001 - surfaced as a typed error
        raise LiveNexradError(f"Could not list NEXRAD archive for {station} {target:%Y-%m-%d}: {exc}") from exc
    code = getattr(resp, "status_code", 0)
    if code != 200:
        raise LiveNexradError(f"Could not list NEXRAD archive for {station} {target:%Y-%m-%d}: HTTP {code}")
    try:
        keys = _parse_s3_listing(getattr(resp, "content", b"") or b"")
    except ET.ParseError as exc:
        raise LiveNexradError(f"Bad archive listing XML from NOAA S3: {exc}") from exc
    entries: list[ArchiveVolumeEntry] = []
    seen: set[str] = set()
    for key in keys:
        if key in seen or not _archive_key_ok(station, key):
            continue
        scan_time = _scan_time_from_key(key, station)
        if scan_time is None:
            continue
        # Filter to the requested UTC day in case the listing includes neighbours.
        if scan_time.date() != target:
            continue
        seen.add(key)
        entries.append(
            ArchiveVolumeEntry(
                key=key,
                url=S3_BUCKET_URL + "/" + quote(key, safe="/"),
                station_id=station,
                scan_time=scan_time,
            )
        )
    entries.sort(key=lambda item: (item.scan_time, item.key))
    return entries


def fetch_archive_volume(
    station_id: str,
    key: str,
    *,
    cache_dir: str | Path | None = None,
    session: Any = None,
    timeout: float = 20.0,
    site: RadarSite | None = None,
) -> LiveVolumeScan:
    """Download (or reuse cached) and decode one archived volume as a replay."""
    station = _clean_station(station_id)
    if not _archive_key_ok(station, key):
        raise LiveNexradError(f"Invalid NEXRAD archive key for {station}: {key!r}")
    scan_time = _scan_time_from_key(key, station)
    if scan_time is None:
        raise LiveNexradError(f"Archive key has no scan time for {station}: {key!r}")
    url = S3_BUCKET_URL + "/" + quote(key, safe="/")
    root = archive_cache_dir(cache_dir) / station
    root.mkdir(parents=True, exist_ok=True)
    name = key.rsplit("/", 1)[-1]
    if not name or "/" in name or name in {".", ".."}:
        raise LiveNexradError(f"Invalid NEXRAD archive key for {station}: {key!r}")
    path = root / name
    if not (path.exists() and path.stat().st_size > 0):
        sess = session or requests
        try:
            resp = sess.get(url, timeout=timeout, headers={"User-Agent": ARCHIVE_USER_AGENT})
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
        _prune_archive_cache(root)
    try:
        return decode_level2_file(
            path,
            station,
            site=site,
            is_live=False,
            source_key=key,
            source_url=url,
            scan_time=scan_time,
            product=PRODUCT_REFLECTIVITY,
        )
    except LiveNexradDecodeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LiveNexradDecodeError(f"Could not decode archived {station} volume: {exc}", station_id=station) from exc


def _prune_archive_cache(root: Path, keep: int = MAX_ARCHIVE_FILES) -> None:
    try:
        files = sorted(root.glob("*_V06*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[keep:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass


__all__ = [
    "ARCHIVE_USER_AGENT",
    "ArchiveVolumeEntry",
    "MAX_ARCHIVE_FILES",
    "archive_cache_dir",
    "fetch_archive_volume",
    "list_archive_volumes",
]
