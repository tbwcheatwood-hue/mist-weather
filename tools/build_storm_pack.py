#!/usr/bin/env python3
"""Build the reproducible offline KTLX storm pack from pinned Level II objects.

Usage:
    .venv/bin/python tools/build_storm_pack.py [--raw-dir build/raw] [--out mist_weather/data/storm_pack]

Requires MetPy (development dependency). The runtime app only reads the pack.

Source: NOAA NEXRAD Level II archive, KTLX (Oklahoma City / Twin Lakes), 20 May 2013.
Objects are pinned by key, byte size and SHA-256. The compact pack keeps four
scans; the 20:16:43 UTC scan is deliberately left out and shown as a missing
slot in the replay sequence. No frame is interpolated across that gap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mist_weather.contracts import QUALITY_GATE, QUALITY_GRIDDED, QUALITY_NONE  # noqa: E402
from mist_weather.util import iso_utc  # noqa: E402

BUCKET = "https://unidata-nexrad-level2.s3.amazonaws.com"
PREFIX = "2013/05/20/KTLX"

EVENT = {
    "id": "KTLX-20130520-moore",
    "title": "Moore, Oklahoma tornado — 20 May 2013",
    "station": "KTLX",
    "station_name": "Oklahoma City / Twin Lakes, OK (KTLX)",
    "time_range_utc": ["2013-05-20T20:12:29Z", "2013-05-20T20:38:00Z"],
    "product": "NEXRAD Level II super-resolution reflectivity (V06, dual-pol volume)",
}
ATTRIBUTION = (
    "NOAA National Centers for Environmental Information (NCEI) and NOAA National Weather Service. "
    "NEXRAD Level II data are U.S. Government works in the public domain. "
    "This compact research pack redistributes derived reflectivity grids, not raw archive files, "
    "and is not an official warning product."
)

# Frame order. The 20:16:43 object exists upstream but is omitted from the compact pack.
SEQUENCE = [
    {"frame_id": "KTLX-20130520-201229", "key": "KTLX20130520_201229_V06.gz", "included": True},
    {"frame_id": "KTLX-20130520-201643", "key": "KTLX20130520_201643_V06.gz", "included": False},
    {"frame_id": "KTLX-20130520-202058", "key": "KTLX20130520_202058_V06.gz", "included": True},
    {"frame_id": "KTLX-20130520-202928", "key": "KTLX20130520_202928_V06.gz", "included": True},
    {"frame_id": "KTLX-20130520-203800", "key": "KTLX20130520_203800_V06.gz", "included": True},
]

GRID = {
    "lat_min": 35.12,
    "lat_max": 35.56,
    "lon_min": -97.68,
    "lon_max": -97.28,
    "z_min_km": 0.5,
    "z_max_km": 18.0,
    "dx_km": 0.5,
    "dy_km": 0.5,
    "dz_km": 0.5,
}
RE_EFFECTIVE_KM = 6371.0088 * 4.0 / 3.0
DEG_LAT_KM = 111.32


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_object(key: str, raw_dir: Path) -> tuple[Path, int, str]:
    import requests

    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / key
    url = f"{BUCKET}/{PREFIX}/{key}"
    if not path.exists() or path.stat().st_size == 0:
        print(f"  fetching {url}")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with path.open("wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
    return path, path.stat().st_size, sha256_file(path)


def time_from_radial(hdr) -> datetime:
    # MetPy stores NEXRAD day number as days since 1970-01-01 + 1.
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=int(hdr.date) - 1, milliseconds=int(hdr.time_ms))


def beam_height_km(range_km: np.ndarray, elev_deg: float, site_m: float) -> np.ndarray:
    elev = np.radians(elev_deg)
    return (
        site_m / 1000.0
        + np.sqrt(range_km ** 2 + RE_EFFECTIVE_KM ** 2 + 2.0 * range_km * RE_EFFECTIVE_KM * np.sin(elev))
        - RE_EFFECTIVE_KM
    )


def grid_shape(radar_lat: float, radar_lon: float) -> tuple[int, int, int]:
    coslat = math.cos(math.radians(radar_lat))
    xmin = (GRID["lon_min"] - radar_lon) * DEG_LAT_KM * coslat
    xmax = (GRID["lon_max"] - radar_lon) * DEG_LAT_KM * coslat
    ymin = (GRID["lat_min"] - radar_lat) * DEG_LAT_KM
    ymax = (GRID["lat_max"] - radar_lat) * DEG_LAT_KM
    nx = int(round((xmax - xmin) / GRID["dx_km"])) + 1
    ny = int(round((ymax - ymin) / GRID["dy_km"])) + 1
    nz = int(round((GRID["z_max_km"] - GRID["z_min_km"]) / GRID["dz_km"])) + 1
    return nx, ny, nz


def decode_volume(path: Path, frame_id: str, scan_time_hint: str) -> tuple[dict, dict[str, np.ndarray]]:
    from metpy.io import Level2File

    l2 = Level2File(str(path))
    first = l2.sweeps[0][0]
    radar_lat = float(first[1].lat)
    radar_lon = float(first[1].lon)
    site_m = float(first[1].site_amsl)
    nx, ny, nz = grid_shape(radar_lat, radar_lon)
    xmin = (GRID["lon_min"] - radar_lon) * DEG_LAT_KM * math.cos(math.radians(radar_lat))
    ymin = (GRID["lat_min"] - radar_lat) * DEG_LAT_KM

    shape = (nz, ny, nx)
    dbz = np.full(shape, np.nan, dtype=np.float32)
    quality = np.zeros(shape, dtype=np.uint8)
    gate_az = np.full(shape, np.nan, dtype=np.float32)
    gate_range = np.full(shape, np.nan, dtype=np.float32)
    gate_sweep = np.full(shape, -1, dtype=np.int16)
    gate_elev = np.full(shape, np.nan, dtype=np.float32)

    sweeps_meta: list[dict] = []
    first_scan_time: datetime | None = None
    last_scan_time: datetime | None = None
    total_gates = 0

    for si, sweep in enumerate(l2.sweeps):
        elev = float(sweep[0][0].el_angle)
        gate_width = 0.25
        first_gate = 2.125
        max_range = 0.0
        for radial in sweep:
            hdr = radial[0]
            t = time_from_radial(hdr)
            first_scan_time = t if first_scan_time is None or t < first_scan_time else first_scan_time
            last_scan_time = t if last_scan_time is None or t > last_scan_time else last_scan_time
            ref = radial[4].get(b"REF")
            if not ref or ref[1] is None:
                continue
            block, values = ref
            values = np.asarray(values, dtype=np.float32)
            gw = float(block.gate_width)
            fg = float(block.first_gate)
            gate_width, first_gate = gw, fg
            n = len(values)
            if n == 0:
                continue
            ranges = (fg + gw * np.arange(n, dtype=np.float32)).astype(np.float32)
            max_range = max(max_range, float(ranges[-1]))
            # Region is 15-45 km from KTLX; skip gates outside a generous box.
            keep = (ranges >= 2.0) & (ranges <= 70.0) & np.isfinite(values)
            if not np.any(keep):
                continue
            r = ranges[keep]
            v = values[keep]
            az = float(hdr.az_angle) % 360.0
            azr = math.radians(az)
            x = r * math.sin(azr)
            y = r * math.cos(azr)
            lat = radar_lat + y / DEG_LAT_KM
            lon = radar_lon + x / (DEG_LAT_KM * math.cos(math.radians(radar_lat)))
            z = beam_height_km(r, elev, site_m)
            inside = (
                (lat >= GRID["lat_min"]) & (lat <= GRID["lat_max"])
                & (lon >= GRID["lon_min"]) & (lon <= GRID["lon_max"])
                & (z >= GRID["z_min_km"] - GRID["dz_km"]) & (z <= GRID["z_max_km"] + GRID["dz_km"])
            )
            if not np.any(inside):
                continue
            r, v, x, y, z, lat, lon = r[inside], v[inside], x[inside], y[inside], z[inside], lat[inside], lon[inside]
            ix = np.rint((x - xmin) / GRID["dx_km"]).astype(np.int32)
            iy = np.rint((y - ymin) / GRID["dy_km"]).astype(np.int32)
            iz = np.rint((z - GRID["z_min_km"]) / GRID["dz_km"]).astype(np.int32)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
            if not np.any(ok):
                continue
            r, v, x, y, z = r[ok], v[ok], x[ok], y[ok], z[ok]
            ix, iy, iz = ix[ok], iy[ok], iz[ok]
            # Distance from the gate to the voxel centre: nearest gate wins.
            vx = xmin + ix * GRID["dx_km"]
            vy = ymin + iy * GRID["dy_km"]
            vz = GRID["z_min_km"] + iz * GRID["dz_km"]
            dist = np.sqrt((x - vx) ** 2 + (y - vy) ** 2 + (z - vz) ** 2)
            total_gates += int(len(v))
            # Sort descending: nearest candidates are written last and win.
            order = np.argsort(-dist)
            fi = ((iz * ny + iy) * nx + ix)[order]
            dbz.reshape(-1)[fi] = v[order]
            quality.reshape(-1)[fi] = QUALITY_GATE
            gate_az.reshape(-1)[fi] = az
            gate_range.reshape(-1)[fi] = r[order]
            gate_sweep.reshape(-1)[fi] = si
            gate_elev.reshape(-1)[fi] = elev
        sweeps_meta.append({
            "index": si,
            "elevation_deg": round(elev, 4),
            "gate_width_km": round(gate_width, 4),
            "first_gate_km": round(first_gate, 4),
            "max_range_km": round(max_range, 2) if max_range else 230.0,
        })

    # Gridding estimate: fill a face-adjacent gap only when at least two
    # measured neighbours surround it. Mark it QUALITY_GRIDDED, never gate data.
    measured = quality == QUALITY_GATE
    neighbor_sum = np.zeros(shape, dtype=np.float32)
    neighbor_count = np.zeros(shape, dtype=np.uint8)
    for axis in (0, 1, 2):
        for shift in (1, -1):
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if shift == 1:
                src[axis] = slice(1, None)
                dst[axis] = slice(None, -1)
            else:
                src[axis] = slice(None, -1)
                dst[axis] = slice(1, None)
            m = measured[tuple(src)]
            neighbor_sum[tuple(dst)] += np.where(m, np.nan_to_num(dbz[tuple(src)], nan=0.0), 0.0)
            neighbor_count[tuple(dst)] += m.astype(np.uint8)
    fill = (quality == QUALITY_NONE) & (neighbor_count >= 2)
    dbz[fill] = neighbor_sum[fill] / neighbor_count[fill]
    quality[fill] = QUALITY_GRIDDED
    # Contributing neighbours are stored by setting sweep to -2 for gridded fill.
    gate_sweep[fill] = -2

    # Column-maximum reflectivity for the 2D Radar Room map.
    safe = np.where(np.isfinite(dbz), dbz, -np.inf)
    best_iz = np.argmax(safe, axis=0)
    yy, xx = np.indices((ny, nx))
    comp_dbz = dbz[best_iz, yy, xx].astype(np.float32)
    comp_q = quality[best_iz, yy, xx].astype(np.uint8)
    comp_sweep = gate_sweep[best_iz, yy, xx].astype(np.int16)

    # Sanity: NaN and quality mask must agree.
    assert np.all(np.isfinite(dbz) == (quality != QUALITY_NONE)), "NaN/mask mismatch"
    assert np.all(np.isfinite(comp_dbz) == (comp_q != QUALITY_NONE)), "NaN/mask mismatch (composite)"

    scan_time = first_scan_time or datetime.fromisoformat(scan_time_hint.replace("Z", "+00:00"))
    meta = {
        "frame_id": frame_id,
        "station": "KTLX",
        "radar_lat": radar_lat,
        "radar_lon": radar_lon,
        "radar_elevation_m": site_m,
        "vcp": int(first[1].vcp),
        "scan_time": iso_utc(scan_time),
        "scan_time_last_radial": iso_utc(last_scan_time),
        "volume_id": f"KTLX{scan_time.strftime('%Y%m%d_%H%M%S')}_V06",
        "sweeps": sweeps_meta,
        "grid": dict(GRID, nx=nx, ny=ny, nz=nz),
        "counts": {
            "gates_considered": total_gates,
            "measured_voxels": int(np.sum(quality == QUALITY_GATE)),
            "gridded_voxels": int(np.sum(quality == QUALITY_GRIDDED)),
            "empty_voxels": int(np.sum(quality == QUALITY_NONE)),
            "max_dbz": float(np.nanmax(dbz)),
        },
    }
    arrays = {
        "dbz": dbz,
        "quality": quality,
        "gate_azimuth_deg": gate_az,
        "gate_range_km": gate_range,
        "gate_sweep": gate_sweep,
        "gate_elevation_deg": gate_elev,
        "composite_dbz": comp_dbz,
        "composite_quality": comp_q,
        "composite_source_sweep": comp_sweep,
    }
    return meta, arrays


def direct_gate_lookup(path: Path, lat: float, lon: float, z_km: float) -> dict | None:
    """Independent second pass over the raw scan: nearest polar gate to a 3D point.

    This bypasses the grid used by decode_volume, so reference samples can be
    compared against the pack without sharing the gridding code path.
    """
    from metpy.io import Level2File

    l2 = Level2File(str(path))
    first = l2.sweeps[0][0]
    rlat, rlon, site_m = float(first[1].lat), float(first[1].lon), float(first[1].site_amsl)
    # Convert target point to radar-centric east/north km (small-domain approximation).
    y_t = (lat - rlat) * DEG_LAT_KM
    x_t = (lon - rlon) * DEG_LAT_KM * math.cos(math.radians(rlat))
    target_r = math.hypot(x_t, y_t)
    target_az = math.degrees(math.atan2(x_t, y_t)) % 360.0
    best = None
    best_dist = 1e9
    for si, sweep in enumerate(l2.sweeps):
        elev = float(sweep[0][0].el_angle)
        for radial in sweep:
            hdr = radial[0]
            ref = radial[4].get(b"REF")
            if not ref or ref[1] is None:
                continue
            block, values = ref
            az = float(hdr.az_angle) % 360.0
            da = abs((az - target_az + 180.0) % 360.0 - 180.0)
            if da > 3.0:
                continue
            ranges = float(block.first_gate) + float(block.gate_width) * np.arange(len(values), dtype=np.float32)
            if len(ranges) == 0 or target_r < ranges[0] - 1 or target_r > ranges[-1] + 1:
                continue
            gi = int(np.argmin(np.abs(ranges - target_r)))
            val = float(values[gi])
            if not math.isfinite(val):
                continue
            r = float(ranges[gi])
            h = float(beam_height_km(np.array([r]), elev, site_m)[0])
            # 3D distance between the gate and the requested point.
            gx, gy = r * math.sin(math.radians(az)), r * math.cos(math.radians(az))
            dist = math.sqrt((gx - x_t) ** 2 + (gy - y_t) ** 2 + (h - z_km) ** 2)
            if dist < best_dist:
                best_dist = dist
                best = {
                    "dbz": val,
                    "gate_azimuth_deg": round(az, 4),
                    "gate_range_km": round(r, 4),
                    "sweep_index": si,
                    "elevation_deg": round(elev, 4),
                    "beam_height_km": round(h, 4),
                    "distance_km": round(dist, 4),
                }
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "build" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "mist_weather" / "data" / "storm_pack"))
    ap.add_argument("--no-download", action="store_true", help="use only files already in --raw-dir")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("frame_*.npz"):
        old.unlink()

    objects: dict[str, dict] = {}
    frames_manifest: list[dict] = []
    all_arrays: dict[str, dict[str, np.ndarray]] = {}
    first_radar = None

    for spec in SEQUENCE:
        key = spec["key"]
        path = raw_dir / key
        if not path.exists():
            if args.no_download:
                raise SystemExit(f"missing raw object {path}; rerun without --no-download")
            import requests
            raw_dir.mkdir(parents=True, exist_ok=True)
            url = f"{BUCKET}/{PREFIX}/{key}"
            print(f"fetching {url}")
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with path.open("wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
        size = path.stat().st_size
        digest = sha256_file(path)
        url = f"{BUCKET}/{PREFIX}/{key}"
        objects[key] = {"key": key, "url": url, "bytes": size, "sha256": digest, "included": spec["included"]}
        frame_id = spec["frame_id"]
        if not spec["included"]:
            ts = datetime.strptime(key.split("_")[1], "%H%M%S").replace(
                year=2013, month=5, day=20, tzinfo=timezone.utc
            )
            frames_manifest.append({
                "frame_id": frame_id,
                "time": iso_utc(ts),
                "label": ts.strftime("%H:%M:%S UTC"),
                "missing": True,
                "source_id": key[:-3],
                "source_key": key,
                "reason": (
                    f"{key[:-3]} exists in the upstream archive but is not bundled in this compact "
                    "four-scan pack. No observation is displayed for this slot; MIST does not fill it."
                ),
            })
            print(f"gap slot {frame_id} ({key} omitted from compact pack)")
            continue
        print(f"decoding {key} ({size / 1e6:.1f} MB gz)")
        hint = datetime.strptime(key.split("_")[1], "%H%M%S").replace(
            year=2013, month=5, day=20, tzinfo=timezone.utc
        ).isoformat()
        meta, arrays = decode_volume(path, frame_id, hint)
        meta["source_id"] = key[:-3]
        meta["source_key"] = key
        meta["file"] = f"frame_{frame_id}.npz"
        all_arrays[frame_id] = arrays
        if first_radar is None:
            first_radar = meta
        frames_manifest.append({
            "frame_id": frame_id,
            "time": meta["scan_time"],
            "label": datetime.fromisoformat(meta["scan_time"].replace("Z", "+00:00")).strftime("%H:%M:%S UTC"),
            "missing": False,
            "source_id": meta["source_id"],
            "source_key": key,
            "file": meta["file"],
            "volume_id": meta["volume_id"],
            "sweeps": meta["sweeps"],
            "counts": meta["counts"],
            "sha256": digest,
        })

    # Reference samples from a second, polar-domain pass over one raw scan.
    ref_frame = next(f for f in frames_manifest if not f["missing"])
    raw_path = raw_dir / ref_frame["source_key"]
    grid = first_radar["grid"]
    tmp = all_arrays[ref_frame["frame_id"]]
    dbz_arr, q_arr = tmp["dbz"], tmp["quality"]
    # Pick candidate grid points with strong echo and measured-gate quality.
    measured_xyz = np.argwhere((q_arr == QUALITY_GATE) & (dbz_arr >= 35.0))
    rng = np.random.default_rng(20130520)
    if len(measured_xyz):
        picks = measured_xyz[rng.choice(len(measured_xyz), size=min(6, len(measured_xyz)), replace=False)]
    else:
        picks = np.argwhere(q_arr == QUALITY_GATE)[:4]
    reference_samples = []
    for iz, iy, ix in picks:
        lat = GRID["lat_min"] + (iy / (grid["ny"] - 1)) * (GRID["lat_max"] - GRID["lat_min"])
        lon = GRID["lon_min"] + (ix / (grid["nx"] - 1)) * (GRID["lon_max"] - GRID["lon_min"])
        z_km = GRID["z_min_km"] + iz * GRID["dz_km"]
        raw_ref = direct_gate_lookup(raw_path, lat, lon, z_km)
        if raw_ref is None:
            continue
        reference_samples.append({
            "frame_id": ref_frame["frame_id"],
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "z_km": round(float(z_km), 3),
            "grid_dbz": round(float(dbz_arr[iz, iy, ix]), 3),
            "reference_dbz": round(float(raw_ref["dbz"]), 3),
            "reference": raw_ref,
        })

    for f in frames_manifest:
        if f["missing"]:
            continue
        arrays = all_arrays[f["frame_id"]]
        path = out / f["file"]
        np.savez_compressed(path, **arrays)
        f["bytes"] = path.stat().st_size
        f["shape"] = list(arrays["dbz"].shape)

    manifest = {
        "pack_version": 1,
        "name": "KTLX 20 May 2013 Moore tornado compact reflectivity pack",
        "event": EVENT,
        "attribution": ATTRIBUTION,
        "source": {
            "provider": "NOAA NEXRAD Level II archive via Unidata public S3 mirror",
            "bucket": BUCKET,
            "prefix": PREFIX,
            "decoder": "MetPy 1.7.1 Level2File (tested decoder); grids built by tools/build_storm_pack.py",
            "processing": (
                "Each radial REF gate is placed on the nearest 0.5 km east/north/0.5 km height voxel "
                "using the 4/3-Earth beam-height model; nearest gate wins. Face-adjacent gaps with at "
                "least two measured neighbours are filled with their mean and marked estimated-by-gridding. "
                "All other empty voxels stay missing and are marked outside coverage."
            ),
            "coordinate_frame": (
                "Grid x = east km, y = north km relative to KTLX; stored as regular lat/lon/height. "
                "Horizontal spacing 0.5 km; vertical spacing 0.5 km. Height datum: km above mean sea level, "
                "using KTLX site elevation 369 m and standard 4/3-Earth refraction. No terrain blocking is modelled."
            ),
            "beam_assumptions": "Standard refraction (4/3 Earth radius); no partial beam blockage correction; no attenuation correction.",
            "interpolation": "Gate splat: nearest gate per voxel. No interpolation across missing slots. Slice rendering may interpolate visuals; inspector reports nearest voxel quality.",
            "reflectivity_units": "dBZ",
            "data_rights": "U.S. Government work (public domain); attribution requested.",
            "excluded_products": "Radial velocity is not included in v1.",
        },
        "radar": {
            "station": "KTLX",
            "lat": round(first_radar["radar_lat"], 6),
            "lon": round(first_radar["radar_lon"], 6),
            "elevation_m": first_radar["radar_elevation_m"],
            "vcp": first_radar["vcp"],
            "site_name": EVENT["station_name"],
        },
        "grid": grid,
        "quality_codes": {"0": "outside coverage", "1": "measured at radar gate", "2": "estimated by gridding"},
        "sequence": [f["frame_id"] for f in frames_manifest],
        "frames": frames_manifest,
        "source_objects": list(objects.values()),
        "reference_samples": reference_samples,
        "pack_bytes": sum(f.get("bytes", 0) for f in frames_manifest if not f["missing"]),
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Checksums of shipped pack files for later verification.
    checks = {"files": {}}
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.json":
            checks["files"][p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    (out / "SHA256SUMS.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")

    print("\nPack written:", out)
    for f in frames_manifest:
        if f["missing"]:
            print(f"  {f['label']}  MISSING  {f['frame_id']}")
        else:
            c = f["counts"]
            print(f"  {f['label']}  {f['bytes'] / 1e6:.2f} MB  max {c['max_dbz']:.1f} dBZ  "
                  f"gate={c['measured_voxels']} gridded={c['gridded_voxels']} empty={c['empty_voxels']}")
    print(f"  total pack bytes: {manifest['pack_bytes'] / 1e6:.2f} MB, reference samples: {len(reference_samples)}")
    for s in reference_samples:
        print(f"  ref {s['frame_id']} ({s['lat']:.3f},{s['lon']:.3f},{s['z_km']:.1f} km): "
              f"grid {s['grid_dbz']} vs polar {s['reference_dbz']} dBZ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
