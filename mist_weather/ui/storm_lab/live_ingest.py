"""Live NEXRAD → 3D voxel ingestion for Storm Lab.

Pure NumPy/SciPy-free helpers. No Qt, no network, no UI thread blocking. The
same routines serve real-time chunk volumes (assembled radials in
``LiveVolumeScan``) and already gridded ``DerivedVolume`` objects. Optional
storm-cell bounding-box cropping keeps interactive inspection responsive.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import numpy as np

from ...contracts import (
    QUALITY_GATE,
    QUALITY_GRIDDED,
    QUALITY_NONE,
    DataProvenance,
    DerivedVolume,
    LiveVolumeScan,
    RadarScan,
    RadarSweep,
)
from ...util import utcnow


@dataclass
class LiveIngestResult:
    """Result of one live volume ingestion pass."""

    volume: DerivedVolume
    quality: np.ndarray
    gate_count: int = 0
    cropped: bool = False
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    elapsed_ms: float = 0.0
    detail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def tensor(self) -> np.ndarray:
        """``[nz, ny, nx]`` float32 values in the renderer's native layout."""
        return np.asarray(self.volume.dbz, dtype=np.float32)


def _beam_height_km(slant_km: np.ndarray, elevation_deg: float, site_elevation_m: float) -> np.ndarray:
    """4/3-Earth refraction beam height above mean sea level."""
    re_eff = 8494.0  # km, 4/3 Earth radius
    elev = math.radians(float(elevation_deg))
    r = np.asarray(slant_km, dtype=np.float32)
    return np.sqrt(r * r + re_eff * re_eff + 2.0 * r * re_eff * math.sin(elev)) - re_eff + site_elevation_m / 1000.0


def _normalize_radials(radials: Iterable[dict], product: str) -> list[dict]:
    key = "velocity" if str(product).lower().startswith("vel") else "reflectivity"
    out: list[dict] = []
    for radial in radials:
        if not isinstance(radial, dict):
            continue
        try:
            elev = float(radial["elevation"])
            az = float(radial["azimuth"]) % 360.0
            gw = float(radial["gate_spacing_km"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(elev) and math.isfinite(az) and math.isfinite(gw)):
            continue
        if not (-5.0 <= elev <= 90.0) or gw <= 0.0:
            continue
        vals = radial.get(key)
        if vals is None and key == "velocity":
            vals = radial.get("vel")
        if vals is None:
            # Never substitute reflectivity for velocity: that would fabricate
            # a wind field from dBZ. Skip radials that lack the requested product.
            continue
        arr = np.asarray(vals, dtype=np.float32).ravel()
        if arr.size == 0:
            continue
        clean = dict(radial)
        clean["_values"] = arr
        clean["_elev"] = elev
        clean["_az"] = az
        clean["_gw"] = gw
        clean["_first"] = float(radial.get("first_gate_km", 2.125) or 2.125)
        out.append(clean)
    return out


def voxelize_radials(
    radials: Iterable[dict],
    *,
    station_id: str,
    lat: float,
    lon: float,
    elevation_m: float = 0.0,
    scan_time: datetime | None = None,
    product: str = "reflectivity",
    max_range_km: float = 230.0,
    nx: int = 96,
    ny: int = 96,
    nz: int = 28,
    z_min_km: float = 0.5,
    z_max_km: float = 18.0,
    is_live: bool = True,
    source_key: str = "",
) -> LiveIngestResult:
    """Vectorized spherical→Cartesian voxelization of Level II radials.

    The grid matches :func:`mist_weather.radar.live_nexrad._radials_to_volume`:
    a regular lat/lon/height box centered on the radar, ``[nz, ny, nx]``.
    Every gate is projected in one NumPy pass; collisions keep the strongest
    reflectivity gate (or the nearest gate for velocity).
    """
    import time as _time

    t0 = _time.perf_counter()
    product = "velocity" if str(product or "").lower().startswith("vel") else "reflectivity"
    value_key = "velocity" if product == "velocity" else "reflectivity"
    msgs = _normalize_radials(radials, product)
    if not msgs:
        raise ValueError("no usable radials for voxelization")

    lat0, lon0 = float(lat), float(lon)
    nx, ny, nz = max(2, int(nx)), max(2, int(ny)), max(2, int(nz))
    half_lat = min(4.0, max_range_km / 111.32)
    coslat = max(0.2, math.cos(math.radians(lat0)))
    half_lon = min(8.0, max_range_km / (111.32 * coslat))
    lat_min, lat_max = lat0 - half_lat, lat0 + half_lat
    lon_min, lon_max = lon0 - half_lon, lon0 + half_lon
    dx_km = max(0.25, (2.0 * max_range_km) / max(1, nx - 1))
    dy_km = dx_km
    dz_km = (z_max_km - z_min_km) / max(1, nz - 1)

    # Group radials by elevation so sweep metadata stays stable.
    elev_keys = sorted({round(r["_elev"], 1) for r in msgs})
    sweep_index = {e: i for i, e in enumerate(elev_keys)}
    sweep_angles = np.array(elev_keys, dtype=np.float32)

    # Flatten every valid gate once.
    chunks_ix: list[np.ndarray] = []
    chunks_iy: list[np.ndarray] = []
    chunks_iz: list[np.ndarray] = []
    chunks_v: list[np.ndarray] = []
    chunks_rng: list[np.ndarray] = []
    chunks_az: list[np.ndarray] = []
    chunks_sw: list[np.ndarray] = []
    for radial in msgs:
        vals = radial["_values"]
        gw = radial["_gw"]
        first = radial["_first"] if math.isfinite(radial["_first"]) and radial["_first"] >= 0 else 2.125
        ranges = first + np.arange(vals.size, dtype=np.float32) * gw
        valid = np.isfinite(vals) & (ranges <= max_range_km + gw)
        if not np.any(valid):
            continue
        rng = ranges[valid]
        v = vals[valid]
        azr = math.radians(radial["_az"])
        elev = radial["_elev"]
        ground = rng * math.cos(math.radians(elev))
        glat = lat0 + ground * math.cos(azr) / 111.32
        glon = lon0 + ground * math.sin(azr) / (111.32 * coslat)
        gh = _beam_height_km(rng, elev, elevation_m)
        ix = np.rint((glon - lon_min) / (lon_max - lon_min) * (nx - 1)).astype(np.int32)
        iy = np.rint((glat - lat_min) / (lat_max - lat_min) * (ny - 1)).astype(np.int32)
        iz = np.rint((gh - z_min_km) / dz_km).astype(np.int32)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        if not np.any(ok):
            continue
        chunks_ix.append(ix[ok])
        chunks_iy.append(iy[ok])
        chunks_iz.append(iz[ok])
        chunks_v.append(v[ok].astype(np.float32))
        chunks_rng.append(rng[ok].astype(np.float32))
        chunks_az.append(np.full(int(np.count_nonzero(ok)), radial["_az"], dtype=np.float32))
        chunks_sw.append(np.full(int(np.count_nonzero(ok)), sweep_index[round(elev, 1)], dtype=np.int16))

    if not chunks_ix:
        raise ValueError("no radar gates fell inside the voxel grid")

    ix = np.concatenate(chunks_ix)
    iy = np.concatenate(chunks_iy)
    iz = np.concatenate(chunks_iz)
    vals = np.concatenate(chunks_v)
    rngs = np.concatenate(chunks_rng)
    azs = np.concatenate(chunks_az)
    sws = np.concatenate(chunks_sw)

    flat = (iz.astype(np.int64) * ny + iy.astype(np.int64)) * nx + ix.astype(np.int64)
    quality = np.zeros((nz, ny, nx), dtype=np.uint8)
    dbz = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    gate_az = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    gate_rng = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    gate_sw = np.full((nz, ny, nx), -1, dtype=np.int16)

    if product == "velocity":
        # Nearest gate (lowest range) wins; sort by range ascending and keep
        # the first occurrence of each voxel.
        order = np.argsort(rngs, kind="stable")
        f_sorted = flat[order]
        _, first_idx = np.unique(f_sorted, return_index=True)
        chosen = order[first_idx]
    else:
        # Strongest reflectivity gate wins: sort ascending so the last write is max.
        order = np.argsort(vals, kind="stable")
        f_sorted = flat[order]
        _, first_idx = np.unique(f_sorted, return_index=True)
        last_idx = np.r_[first_idx[1:], f_sorted.size] - 1
        chosen = order[last_idx]

    sel_f = flat[chosen]
    sel_z = (sel_f // (ny * nx)).astype(np.intp)
    sel_rem = sel_f % (ny * nx)
    sel_y = (sel_rem // nx).astype(np.intp)
    sel_x = (sel_rem % nx).astype(np.intp)
    dbz[sel_z, sel_y, sel_x] = vals[chosen]
    quality[sel_z, sel_y, sel_x] = QUALITY_GATE
    gate_az[sel_z, sel_y, sel_x] = azs[chosen]
    gate_rng[sel_z, sel_y, sel_x] = rngs[chosen]
    gate_sw[sel_z, sel_y, sel_x] = sws[chosen]

    # Column composite: strongest gate for reflectivity, lowest gate for velocity.
    gate_mask = quality == QUALITY_GATE
    has_gate = np.any(gate_mask, axis=0)
    if product == "velocity":
        best_z = np.where(has_gate, np.argmax(gate_mask, axis=0), 0)
    else:
        safe = np.where(gate_mask, dbz, -np.inf)
        best_z = np.argmax(safe, axis=0)
    comp = np.full((ny, nx), np.nan, dtype=np.float32)
    comp_q = np.zeros((ny, nx), dtype=np.uint8)
    comp_s = np.full((ny, nx), -1, dtype=np.int16)
    ys, xs = np.nonzero(has_gate)
    if ys.size:
        zz = best_z[ys, xs]
        comp[ys, xs] = dbz[zz, ys, xs]
        comp_q[ys, xs] = QUALITY_GATE
        comp_s[ys, xs] = gate_sw[zz, ys, xs]

    when = scan_time or utcnow()
    sweeps: list[RadarSweep] = []
    for i, angle in enumerate(sweep_angles):
        group = [r for r in msgs if round(r["_elev"], 1) == round(float(angle), 1)]
        if not group:
            continue
        sample = group[0]
        gw = float(sample["_gw"])
        fg = float(sample["_first"])
        sweeps.append(RadarSweep(
            index=i, elevation_deg=float(angle),
            gate_width_km=gw, first_gate_km=fg,
            max_range_km=fg + gw * float(sample["_values"].size),
        ))

    prov = DataProvenance(
        source_id=f"live-{station_id}-{when:%Y%m%d%H%M%S}",
        source="NOAA NEXRAD Level II (Unidata S3)",
        product="super-resolution " + product + " (V06)",
        coverage=f"{station_id} {max_range_km:.0f} km",
        units="m/s" if product == "velocity" else "dBZ",
        valid_time=when, fetch_time=utcnow(),
        mode="live" if is_live else "replay",
        url="https://unidata-nexrad-level2.s3.amazonaws.com/",
        attribution="NOAA NEXRAD Level II — public domain",
        notes="vectorized live voxel ingestion",
    )
    frame_id = (f"live-{station_id}-{when:%Y%m%d%H%M%S}" if is_live
                else f"archive-{station_id}-{when:%Y%m%d%H%M%S}") + ("-vel" if product == "velocity" else "")
    scan = RadarScan(
        frame_id=frame_id, station=station_id, lat=lat0, lon=lon0,
        elevation_m=float(elevation_m or 0.0), scan_time=when, volume_id=source_key or frame_id,
        product=product, mode="live" if is_live else "replay", sweeps=sweeps,
        source_ids=[source_key] if source_key else [], provenance=prov, is_live=bool(is_live),
    )
    volume = DerivedVolume(
        scan=scan, frame_id=frame_id,
        lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max,
        z_min_km=z_min_km, z_max_km=z_max_km, nx=nx, ny=ny, nz=nz,
        dx_km=dx_km, dy_km=dy_km, dz_km=dz_km,
        dbz=dbz, quality=quality,
        gate_azimuth_deg=gate_az, gate_range_km=gate_rng, gate_sweep=gate_sw,
        composite_dbz=comp, composite_quality=comp_q, composite_source_sweep=comp_s,
        method="vectorized spherical-to-Cartesian voxelization",
    )
    elapsed = (_time.perf_counter() - t0) * 1000.0
    return LiveIngestResult(
        volume=volume, quality=quality, gate_count=int(chosen.size), cropped=False,
        bounds=(lat_min, lon_min, lat_max, lon_max), elapsed_ms=elapsed,
        detail=f"{chosen.size} gates → {nx}×{ny}×{nz} voxels in {elapsed:.1f} ms",
    )


def _copy_volume_slice(volume: DerivedVolume, *, y0: int, y1: int, x0: int, x1: int) -> DerivedVolume:
    """Return a cropped copy of a DerivedVolume (shared scan metadata)."""
    ny = int(y1 - y0)
    nx = int(x1 - x0)
    lat_span = volume.lat_max - volume.lat_min
    lon_span = volume.lon_max - volume.lon_min
    # Match grid_latlon(): index i maps to min + i/(n-1) * span. The cropped
    # grid's first/last indices are y0 and y1-1 from the original volume.
    yden = max(1, volume.ny - 1)
    xden = max(1, volume.nx - 1)
    lat_min = volume.lat_min + (y0 / yden) * lat_span
    lat_max = volume.lat_min + ((y1 - 1) / yden) * lat_span
    lon_min = volume.lon_min + (x0 / xden) * lon_span
    lon_max = volume.lon_min + ((x1 - 1) / xden) * lon_span
    def _crop(arr: np.ndarray, extra_axes: bool = True) -> np.ndarray:
        if extra_axes and arr.ndim == 3:
            return np.ascontiguousarray(arr[:, y0:y1, x0:x1])
        if arr.ndim == 2:
            return np.ascontiguousarray(arr[y0:y1, x0:x1])
        return np.ascontiguousarray(arr)
    kwargs = dict(
        scan=volume.scan, frame_id=volume.frame_id,
        lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max,
        z_min_km=volume.z_min_km, z_max_km=volume.z_max_km,
        nx=nx, ny=ny, nz=volume.nz, dx_km=volume.dx_km, dy_km=volume.dy_km, dz_km=volume.dz_km,
        dbz=_crop(volume.dbz), quality=_crop(volume.quality),
        gate_azimuth_deg=_crop(volume.gate_azimuth_deg),
        gate_range_km=_crop(volume.gate_range_km),
        gate_sweep=_crop(volume.gate_sweep),
        composite_dbz=_crop(volume.composite_dbz),
        composite_quality=_crop(volume.composite_quality),
        composite_source_sweep=_crop(volume.composite_source_sweep),
        method=volume.method + " (cropped to storm cells)",
    )
    out = DerivedVolume(**kwargs)
    for attr in ("velocity", "cc", "zdr", "kdp"):
        arr = getattr(volume, attr, None)
        if isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape == (volume.nz, volume.ny, volume.nx):
            setattr(out, attr, np.ascontiguousarray(arr[:, y0:y1, x0:x1]))
    return out


def crop_volume_to_cells(volume: DerivedVolume, cells: Iterable[Any], *,
                         padding_km: float = 25.0) -> tuple[DerivedVolume, bool]:
    """Crop a volume to the bounding box of tracked cells (with padding).

    Returns ``(volume, cropped)``. When no cells fall inside the grid, the
    original volume is returned unchanged.
    """
    lat_pad = max(0.05, float(padding_km) / 111.32)
    coslat = max(0.2, math.cos(math.radians(0.5 * (volume.lat_min + volume.lat_max))))
    lon_pad = max(0.05, float(padding_km) / (111.32 * coslat))
    lats: list[float] = []
    lons: list[float] = []
    for cell in cells or []:
        try:
            la = float(getattr(cell, "centroid_lat"))
            lo = float(getattr(cell, "centroid_lon"))
        except (TypeError, ValueError, AttributeError):
            continue
        if math.isfinite(la) and math.isfinite(lo):
            lats.append(la)
            lons.append(lo)
    if not lats:
        return volume, False
    lat0 = max(volume.lat_min, min(lats) - lat_pad)
    lat1 = min(volume.lat_max, max(lats) + lat_pad)
    lon0 = max(volume.lon_min, min(lons) - lon_pad)
    lon1 = min(volume.lon_max, max(lons) + lon_pad)
    if lat1 <= lat0 or lon1 <= lon0:
        return volume, False
    yden = max(1, volume.ny - 1)
    xden = max(1, volume.nx - 1)
    y0 = max(0, int(math.floor((lat0 - volume.lat_min) / max(1e-9, volume.lat_max - volume.lat_min) * yden)) - 1)
    y1 = min(volume.ny, int(math.ceil((lat1 - volume.lat_min) / max(1e-9, volume.lat_max - volume.lat_min) * yden)) + 2)
    x0 = max(0, int(math.floor((lon0 - volume.lon_min) / max(1e-9, volume.lon_max - volume.lon_min) * xden)) - 1)
    x1 = min(volume.nx, int(math.ceil((lon1 - volume.lon_min) / max(1e-9, volume.lon_max - volume.lon_min) * xden)) + 2)
    if y1 - y0 < 2 or x1 - x0 < 2:
        return volume, False
    if y0 == 0 and y1 == volume.ny and x0 == 0 and x1 == volume.nx:
        return volume, False
    return _copy_volume_slice(volume, y0=y0, y1=y1, x0=x0, x1=x1), True


def voxelize_scan(
    scan: Any,
    *,
    cells: Iterable[Any] | None = None,
    padding_km: float = 25.0,
    max_range_km: float | None = None,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
) -> LiveIngestResult:
    """Ingest a live/archived scan into a renderer-ready ``DerivedVolume``.

    Accepts a ``LiveVolumeScan``, a ``DerivedVolume``, or a mapping with
    ``radials`` plus station metadata. Gridding is fully vectorized. When
    ``cells`` are supplied the result is cropped to their padded bounding box.
    """
    import time as _time

    t0 = _time.perf_counter()
    if isinstance(scan, LiveVolumeScan):
        base = scan.volume
        radials = getattr(scan, "radials", None)
    elif isinstance(scan, DerivedVolume):
        base = scan
        radials = None
    elif isinstance(scan, dict):
        base = None
        radials = scan.get("radials")
    else:
        base = getattr(scan, "volume", None)
        radials = getattr(scan, "radials", None)

    if base is None and radials:
        meta = scan if isinstance(scan, dict) else {}
        site = getattr(scan, "site", None) or meta.get("site")
        lat = float(meta.get("lat", getattr(site, "lat", 35.333) if site is not None else 35.333))
        lon = float(meta.get("lon", getattr(site, "lon", -97.278) if site is not None else -97.278))
        elev = float(meta.get("elevation_m", getattr(site, "elevation_m", 369.0) if site is not None else 369.0))
        scan_time = meta.get("scan_time", getattr(scan, "scan_time", None))
        if isinstance(scan_time, str):
            try:
                scan_time = datetime.fromisoformat(scan_time.replace("Z", "+00:00"))
            except ValueError:
                scan_time = None
        res = voxelize_radials(
            radials,
            station_id=str(meta.get("station_id", getattr(scan, "station_id", "KTLX"))),
            lat=lat, lon=lon, elevation_m=elev,
            scan_time=scan_time,
            product=str(meta.get("product", getattr(scan, "product", "reflectivity"))),
            max_range_km=float(max_range_km or 230.0),
            nx=int(nx or 96), ny=int(ny or 96), nz=int(nz or 28),
        )
    elif base is not None:
        res = LiveIngestResult(volume=base, quality=np.asarray(base.quality),
                               gate_count=int(np.count_nonzero(np.asarray(base.quality) == QUALITY_GATE)),
                               bounds=(base.lat_min, base.lon_min, base.lat_max, base.lon_max))
    else:
        raise ValueError("scan has no volume or radials to ingest")

    vol = res.volume
    cropped = False
    if cells is not None:
        cropped_vol, cropped = crop_volume_to_cells(vol, cells, padding_km=padding_km)
        if cropped:
            res.volume = cropped_vol
            res.quality = np.asarray(cropped_vol.quality)
            res.cropped = True
            res.bounds = (cropped_vol.lat_min, cropped_vol.lon_min, cropped_vol.lat_max, cropped_vol.lon_max)
    res.elapsed_ms = (_time.perf_counter() - t0) * 1000.0
    return res


__all__ = ["LiveIngestResult", "voxelize_radials", "voxelize_scan", "crop_volume_to_cells"]
