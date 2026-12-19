"""Reader for the offline storm pack. Arrays stay out of SQLite and load lazily."""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np

from ..contracts import (
    QUALITY_GATE,
    QUALITY_GRIDDED,
    QUALITY_LABELS,
    QUALITY_NONE,
    DataProvenance,
    DerivedVolume,
    RadarFrameRef,
    RadarScan,
    RadarSweep,
    TimelineCursor,
    VolumeSample,
)
from ..util import iso_utc, parse_time, utcnow

DEFAULT_PACK_DIR = Path(__file__).resolve().parents[1] / "data" / "storm_pack"


class StormPack:
    """A pinned, reproducible sequence of radar frames with a quality mask."""

    def __init__(self, pack_dir: str | Path | None = None, *, max_cached: int = 3):
        self.pack_dir = Path(pack_dir) if pack_dir else DEFAULT_PACK_DIR
        self.manifest_path = self.pack_dir / "manifest.json"
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, DerivedVolume] = OrderedDict()
        self._max_cached = max(1, int(max_cached))
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.pack_version = int(self.manifest.get("pack_version", 1))
        self._entries = {f["frame_id"]: f for f in self.manifest["frames"]}
        self.frames: list[RadarFrameRef] = [
            RadarFrameRef(
                frame_id=f["frame_id"],
                time=parse_time(f.get("time")),
                label=f.get("label") or f["frame_id"],
                missing=bool(f.get("missing", False)),
                source_id=f.get("source_id", ""),
                reason=f.get("reason", ""),
            )
            for f in self.manifest["frames"]
        ]
        self.peak_cached_bytes = 0

    # ---- metadata -----------------------------------------------------
    @property
    def event(self) -> dict:
        return self.manifest.get("event", {})

    @property
    def attribution(self) -> str:
        return self.manifest.get("attribution", "")

    @property
    def grid(self) -> dict:
        return self.manifest["grid"]

    @property
    def radar(self) -> dict:
        return self.manifest["radar"]

    @property
    def pack_bytes(self) -> int:
        return int(self.manifest.get("pack_bytes", 0))

    def disk_usage_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.pack_dir.glob("*") if p.is_file())

    def sequence(self) -> list[RadarFrameRef]:
        return list(self.frames)

    def initial_index(self) -> int:
        present = [i for i, f in enumerate(self.frames) if not f.missing]
        return present[0] if present else 0

    def make_cursor(self) -> TimelineCursor:
        return TimelineCursor(mode="replay", frames=self.sequence(), index=self.initial_index())

    def frame_index(self, frame_id: str) -> int:
        for i, f in enumerate(self.frames):
            if f.frame_id == frame_id:
                return i
        return -1

    def source_ids(self) -> list[str]:
        return [f.source_id for f in self.frames if f.source_id]

    def known_source_ids(self) -> set[str]:
        ids: set[str] = set()
        for f in self.frames:
            ids.add(f.frame_id)
            if f.source_id:
                ids.add(f.source_id)
        for obj in self.manifest.get("source_objects", []):
            ids.add(obj["key"])
            if obj["key"].endswith(".gz"):
                ids.add(obj["key"][:-3])
        return ids

    def reference_samples(self) -> list[dict]:
        return list(self.manifest.get("reference_samples", []))

    # ---- frame loading ------------------------------------------------
    def is_missing(self, frame_id: str) -> bool:
        entry = self._entries.get(frame_id)
        return entry is None or bool(entry.get("missing", False))

    def missing_reason(self, frame_id: str) -> str:
        entry = self._entries.get(frame_id)
        return entry.get("reason", "") if entry else "Unknown frame ID."

    def load_frame(self, frame_id: str) -> DerivedVolume | None:
        """Return None for an explicit missing slot, never a filled-in frame."""
        with self._lock:
            if frame_id in self._cache:
                self._cache.move_to_end(frame_id)
                return self._cache[frame_id]
            entry = self._entries.get(frame_id)
            if entry is None or entry.get("missing", False):
                return None
            path = self.pack_dir / entry["file"]
            with np.load(path, allow_pickle=False) as z:
                dbz = np.array(z["dbz"], dtype=np.float32)
                quality = np.array(z["quality"], dtype=np.uint8)
                gate_az = np.array(z["gate_azimuth_deg"], dtype=np.float32)
                gate_range = np.array(z["gate_range_km"], dtype=np.float32)
                gate_sweep = np.array(z["gate_sweep"], dtype=np.int16)
                comp_dbz = np.array(z["composite_dbz"], dtype=np.float32)
                comp_q = np.array(z["composite_quality"], dtype=np.uint8)
                comp_sweep = np.array(z["composite_source_sweep"], dtype=np.int16)
            if np.any(np.isfinite(dbz) != (quality != QUALITY_NONE)):
                raise ValueError(f"pack frame {frame_id} has a NaN/quality-mask mismatch")
            grid = self.grid
            radar = self.radar
            scan_time = parse_time(entry["time"])
            sweeps = [
                RadarSweep(
                    index=int(s["index"]),
                    elevation_deg=float(s["elevation_deg"]),
                    gate_width_km=float(s.get("gate_width_km", 0.25)),
                    first_gate_km=float(s.get("first_gate_km", 2.125)),
                    max_range_km=float(s.get("max_range_km", 230.0)),
                )
                for s in entry.get("sweeps", [])
            ]
            source = self.manifest.get("source", {})
            prov = DataProvenance(
                source_id=entry["source_id"],
                source="NOAA NEXRAD Level II via Unidata public S3 mirror",
                product="NEXRAD Level II super-resolution reflectivity",
                coverage=f"{radar['station']} · {self.event.get('title', '')}",
                units="dBZ",
                valid_time=scan_time,
                fetch_time=utcnow(),
                mode="replay",
                url=next((o["url"] for o in self.manifest.get("source_objects", []) if o["key"] == entry.get("source_key")), ""),
                attribution=self.attribution,
                notes="Decoder: " + source.get("decoder", "MetPy Level2File"),
            )
            scan = RadarScan(
                frame_id=frame_id,
                station=radar["station"],
                lat=float(radar["lat"]),
                lon=float(radar["lon"]),
                elevation_m=float(radar["elevation_m"]),
                scan_time=scan_time,
                volume_id=entry.get("volume_id", entry["source_id"]),
                product="reflectivity",
                mode="replay",
                sweeps=sweeps,
                source_ids=[entry["source_id"], entry.get("source_key", "")],
                provenance=prov,
            )
            vol = DerivedVolume(
                scan=scan,
                frame_id=frame_id,
                lat_min=float(grid["lat_min"]),
                lat_max=float(grid["lat_max"]),
                lon_min=float(grid["lon_min"]),
                lon_max=float(grid["lon_max"]),
                z_min_km=float(grid["z_min_km"]),
                z_max_km=float(grid["z_max_km"]),
                nx=int(grid["nx"]),
                ny=int(grid["ny"]),
                nz=int(grid["nz"]),
                dx_km=float(grid["dx_km"]),
                dy_km=float(grid["dy_km"]),
                dz_km=float(grid["dz_km"]),
                dbz=dbz,
                quality=quality,
                gate_azimuth_deg=gate_az,
                gate_range_km=gate_range,
                gate_sweep=gate_sweep,
                composite_dbz=comp_dbz,
                composite_quality=comp_q,
                composite_source_sweep=comp_sweep,
            )
            self._cache[frame_id] = vol
            while len(self._cache) > self._max_cached:
                self._cache.popitem(last=False)
            cached = sum(v.dbz.nbytes + v.quality.nbytes + v.gate_azimuth_deg.nbytes + v.gate_range_km.nbytes
                         + v.gate_sweep.nbytes + v.composite_dbz.nbytes for v in self._cache.values())
            self.peak_cached_bytes = max(self.peak_cached_bytes, cached)
            return vol

    def frame(self, index: int) -> DerivedVolume | None:
        """Load by cursor index. Missing slots and out-of-range indices return None."""
        if not (0 <= index < len(self.frames)):
            return None
        ref = self.frames[index]
        if ref.missing:
            return None
        return self.load_frame(ref.frame_id)

    def cached_frames(self) -> list[str]:
        return list(self._cache.keys())

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()


def _nearest_indices(vol: DerivedVolume, lat: float, lon: float, z_km: float) -> tuple[int, int, int] | None:
    in_grid = (vol.lat_min <= lat <= vol.lat_max and vol.lon_min <= lon <= vol.lon_max
               and vol.z_min_km - 1e-6 <= z_km <= vol.z_max_km + 1e-6)
    if not in_grid:
        return None
    ix = int(round((lon - vol.lon_min) / (vol.lon_max - vol.lon_min) * (vol.nx - 1)))
    iy = int(round((lat - vol.lat_min) / (vol.lat_max - vol.lat_min) * (vol.ny - 1)))
    iz = int(round((z_km - vol.z_min_km) / vol.dz_km))
    ix = max(0, min(vol.nx - 1, ix))
    iy = max(0, min(vol.ny - 1, iy))
    iz = max(0, min(vol.nz - 1, iz))
    return iz, iy, ix


def sample_volume(vol: DerivedVolume, lat: float, lon: float, z_km: float) -> VolumeSample:
    """Inspect one location. Reports gate, gridding estimate or unknown space."""
    idx = _nearest_indices(vol, lat, lon, z_km)
    base = dict(
        lat=float(lat), lon=float(lon), z_km=float(z_km),
        source_id=vol.scan.source_ids[0] if vol.scan.source_ids else vol.frame_id,
        frame_id=vol.frame_id,
        scan_time=vol.scan.scan_time,
        contributing_scan=vol.frame_id,
    )
    if idx is None:
        return VolumeSample(
            **base, dbz=None, quality="outside_coverage", quality_label=QUALITY_LABELS[0],
            derivation="Outside the storm pack grid. Unknown space, not clear air.",
            in_grid=False,
        )
    iz, iy, ix = idx
    q = int(vol.quality[iz, iy, ix])
    if q == QUALITY_NONE:
        return VolumeSample(
            **base, dbz=None, quality="outside_coverage", quality_label=QUALITY_LABELS[0],
            derivation=(
                "No radar gate maps to this voxel. This is outside sampled coverage "
                "(above the highest beam, below the lowest beam, or beyond range). Unknown space is not clear air."
            ),
        )
    if q == QUALITY_GATE:
        si = int(vol.gate_sweep[iz, iy, ix])
        sweep = next((s for s in vol.scan.sweeps if s.index == si), None)
        az = float(vol.gate_azimuth_deg[iz, iy, ix])
        rng = float(vol.gate_range_km[iz, iy, ix])
        elev = sweep.elevation_deg if sweep else None
        gw = sweep.gate_width_km if sweep else None
        return VolumeSample(
            **base,
            dbz=float(vol.dbz[iz, iy, ix]),
            quality="measured_gate",
            quality_label=QUALITY_LABELS[1],
            derivation=(
                f"Measured gate value: {vol.scan.station} sweep {si} ({elev:.2f}° elevation), "
                f"azimuth {az:.1f}°, slant range {rng:.2f} km. Value is stored at the grid voxel "
                f"nearest this request (height {vol.z_min_km + iz * vol.dz_km:.1f} km MSL)."
            ) if elev is not None else "Measured radar gate value.",
            sweep_index=si, elevation_deg=elev, azimuth_deg=az, range_km=rng, gate_width_km=gw,
        )
    # QUALITY_GRIDDED: mean of measured face neighbours, done when the pack was built.
    n = 0
    z0, y0, x0 = iz, iy, ix
    for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        zz, yy, xx = z0 + dz, y0 + dy, x0 + dx
        if 0 <= zz < vol.nz and 0 <= yy < vol.ny and 0 <= xx < vol.nx and vol.quality[zz, yy, xx] == QUALITY_GATE:
            n += 1
    return VolumeSample(
        **base,
        dbz=float(vol.dbz[iz, iy, ix]),
        quality="estimated_gridding",
        quality_label=QUALITY_LABELS[2],
        derivation=(
            f"Estimated by gridding: mean of {n} face-adjacent measured gate value"
            f"{'s' if n != 1 else ''}. No radar gate occupies this voxel; the contributing scan is "
            f"{vol.frame_id}. Treat the value as a gridded estimate, not an observation at this point."
        ),
    )


def sample_composite(vol: DerivedVolume, lat: float, lon: float) -> VolumeSample:
    """Inspect the 2D column-maximum map at a location."""
    in_grid = vol.lat_min <= lat <= vol.lat_max and vol.lon_min <= lon <= vol.lon_max
    ix = int(round((lon - vol.lon_min) / (vol.lon_max - vol.lon_min) * (vol.nx - 1))) if in_grid else -1
    iy = int(round((lat - vol.lat_min) / (vol.lat_max - vol.lat_min) * (vol.ny - 1))) if in_grid else -1
    ix = max(0, min(vol.nx - 1, ix))
    iy = max(0, min(vol.ny - 1, iy))
    base = dict(
        lat=float(lat), lon=float(lon), z_km=float("nan"),
        source_id=vol.scan.source_ids[0] if vol.scan.source_ids else vol.frame_id,
        frame_id=vol.frame_id, scan_time=vol.scan.scan_time, contributing_scan=vol.frame_id,
    )
    if not in_grid or int(vol.composite_quality[iy, ix]) == QUALITY_NONE:
        return VolumeSample(
            **base, dbz=None, quality="outside_coverage", quality_label=QUALITY_LABELS[0],
            derivation="No radar echo gate mapped to this map cell. It is shown blank, not as clear air.",
            in_grid=in_grid,
        )
    q = int(vol.composite_quality[iy, ix])
    si = int(vol.composite_source_sweep[iy, ix])
    sweep = next((s for s in vol.scan.sweeps if s.index == si), None)
    if q == QUALITY_GATE:
        return VolumeSample(
            **base, dbz=float(vol.composite_dbz[iy, ix]), quality="measured_gate", quality_label=QUALITY_LABELS[1],
            derivation=(
                "Column maximum: strongest mapped gate in this cell, "
                f"sweep {si}" + (f" ({sweep.elevation_deg:.2f}°)." if sweep else ".")
            ),
            sweep_index=si, elevation_deg=sweep.elevation_deg if sweep else None,
        )
    return VolumeSample(
        **base, dbz=float(vol.composite_dbz[iy, ix]), quality="estimated_gridding", quality_label=QUALITY_LABELS[2],
        derivation=(
            "Estimated by gridding: column maximum comes from a gridded-fill voxel, not a direct gate. "
            f"Contributing scan {vol.frame_id}."
        ),
        sweep_index=si if si >= 0 else None,
    )


# ---- module-level helpers (also usable without an instance) ----------
def sample_grid_latlon(vol: DerivedVolume, lat: float, lon: float) -> tuple[int, int] | None:
    if not (vol.lat_min <= lat <= vol.lat_max and vol.lon_min <= lon <= vol.lon_max):
        return None
    ix = int(round((lon - vol.lon_min) / (vol.lon_max - vol.lon_min) * (vol.nx - 1)))
    iy = int(round((lat - vol.lat_min) / (vol.lat_max - vol.lat_min) * (vol.ny - 1)))
    return max(0, min(vol.ny - 1, iy)), max(0, min(vol.nx - 1, ix))


def grid_latlon(vol: DerivedVolume, iy: int, ix: int) -> tuple[float, float]:
    lat = vol.lat_min + (iy / (vol.ny - 1)) * (vol.lat_max - vol.lat_min)
    lon = vol.lon_min + (ix / (vol.nx - 1)) * (vol.lon_max - vol.lon_min)
    return lat, lon


def format_frame_time(dt: datetime | None) -> str:
    return iso_utc(dt) or "—"
