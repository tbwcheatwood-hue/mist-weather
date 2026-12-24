"""Reader for the offline storm pack. Arrays stay out of SQLite and load lazily."""
from __future__ import annotations

import hashlib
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
        self._verify_checksums()

    # ---- integrity ----------------------------------------------------
    def _safe_pack_path(self, relative: object) -> Path | None:
        """Resolve a manifest path only when it stays inside the pack directory."""
        if not isinstance(relative, str) or not relative.strip():
            return None
        rel = Path(relative.strip())
        if rel.is_absolute():
            return None
        try:
            base = self.pack_dir.resolve()
            target = (self.pack_dir / rel).resolve()
            target.relative_to(base)
        except (OSError, ValueError):
            return None
        return target

    def _verify_checksums(self) -> bool:
        """Validate SHA256SUMS.json when present. Never raises on absent file."""
        sums_path = self.pack_dir / "SHA256SUMS.json"
        if not sums_path.exists():
            return False
        try:
            raw = json.loads(sums_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"storm pack checksum file is unreadable: {exc}") from exc
        files = raw.get("files") if isinstance(raw, dict) else None
        if not isinstance(files, dict) or not files:
            raise ValueError("storm pack checksum file has no file entries")
        for name, info in files.items():
            target = self._safe_pack_path(name)
            if target is None:
                raise ValueError(f"storm pack checksum path escapes pack directory: {name!r}")
            if not isinstance(info, dict):
                raise ValueError(f"storm pack checksum entry is malformed: {name}")
            try:
                data = target.read_bytes()
            except OSError as exc:
                raise ValueError(f"storm pack file is missing: {name}") from exc
            expected_bytes = info.get("bytes")
            expected_len: int | None = None
            if expected_bytes is not None:
                try:
                    expected_len = int(expected_bytes)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"storm pack size entry is malformed: {name}") from exc
            if expected_len is not None and len(data) != expected_len:
                raise ValueError(f"storm pack file size mismatch: {name}")
            expected = str(info.get("sha256") or "").strip().lower()
            if len(expected) != 64:
                raise ValueError(f"storm pack checksum entry is malformed: {name}")
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"storm pack checksum mismatch: {name}")
        return True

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
            path = self._safe_pack_path(entry.get("file"))
            if path is None:
                raise ValueError(f"pack frame {frame_id} has an unsafe or missing file path")
            try:
                with np.load(path, allow_pickle=False) as z:
                    dbz = np.array(z["dbz"], dtype=np.float32)
                    quality = np.array(z["quality"], dtype=np.uint8)
                    gate_az = np.array(z["gate_azimuth_deg"], dtype=np.float32)
                    gate_range = np.array(z["gate_range_km"], dtype=np.float32)
                    gate_sweep = np.array(z["gate_sweep"], dtype=np.int16)
                    comp_dbz = np.array(z["composite_dbz"], dtype=np.float32)
                    comp_q = np.array(z["composite_quality"], dtype=np.uint8)
                    comp_sweep = np.array(z["composite_source_sweep"], dtype=np.int16)
            except (OSError, ValueError, KeyError, EOFError, RuntimeError) as exc:
                raise ValueError(f"pack frame {frame_id} is unreadable: {exc}") from exc
            grid = self.grid
            try:
                nz, ny, nx = int(grid["nz"]), int(grid["ny"]), int(grid["nx"])
                lat_min, lat_max = float(grid["lat_min"]), float(grid["lat_max"])
                lon_min, lon_max = float(grid["lon_min"]), float(grid["lon_max"])
                z_min, z_max = float(grid["z_min_km"]), float(grid["z_max_km"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"pack grid metadata is malformed: {exc}") from exc
            if nz < 1 or ny < 1 or nx < 1 or not (lat_max > lat_min and lon_max > lon_min and z_max >= z_min):
                raise ValueError("pack grid bounds are invalid")
            shape3 = (nz, ny, nx)
            shape2 = (ny, nx)
            if (dbz.shape != shape3 or quality.shape != shape3 or gate_az.shape != shape3
                    or gate_range.shape != shape3 or gate_sweep.shape != shape3
                    or comp_dbz.shape != shape2 or comp_q.shape != shape2 or comp_sweep.shape != shape2):
                raise ValueError(f"pack frame {frame_id} array shapes do not match the manifest grid")
            if np.any(np.isfinite(dbz) != (quality != QUALITY_NONE)):
                raise ValueError(f"pack frame {frame_id} has a NaN/quality-mask mismatch")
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


# ---------------------------------------------------------------------------
# Lightweight synthetic storm-volume builders for tests and demos.
# The pinned historical pack in data/storm_pack is never modified here.
# ---------------------------------------------------------------------------

def synthetic_regimes() -> tuple[str, ...]:
    return ("qlcs", "winter")


def build_synthetic_volume(
    regime: str = "qlcs",
    *,
    nx: int = 64,
    ny: int = 64,
    nz: int = 24,
    product: str | None = None,
    frame_id: str | None = None,
) -> DerivedVolume:
    """Build a deterministic synthetic ``DerivedVolume`` for a storm regime.

    Supported regimes:
      * ``qlcs`` — bow echo with a leading convective line, trailing stratiform
        rain and a rear-inflow jet / bookend vortex in velocity.
      * ``winter`` — stratiform mixed precipitation with a melting-layer
        bright band (enhanced ZDR, lowered CC, peak reflectivity near 3 km).

    The returned volume is REF by default and carries extra 3D product arrays
    as attributes (``velocity``, ``cc``, ``zdr``, ``kdp``, ``et``, ``vil``,
    ``hc``) for dual-field rendering. Pass ``product`` (REF/VEL/SRV/CC/ZDR/
    KDP/ET/VIL/HC) to get a copy whose ``dbz`` array and scan product match
    that product.
    """
    key = str(regime or "qlcs").strip().lower()
    if key not in {"qlcs", "winter"}:
        raise ValueError(f"unknown synthetic regime: {regime!r} (use 'qlcs' or 'winter')")
    nx, ny, nz = max(8, int(nx)), max(8, int(ny)), max(6, int(nz))
    lat_min, lat_max = 35.0, 35.8
    lon_min, lon_max = -97.9, -97.1
    z_min_km, z_max_km = 0.5, 18.0
    dx_km = 2.0 * 44.0 * 1.0 / max(1, nx - 1)
    # x: west→east (-1..1), y: south→north (-1..1), zf: 0..1 height
    x = np.linspace(-1.0, 1.0, nx, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, ny, dtype=np.float32)
    zf = np.linspace(0.0, 1.0, nz, dtype=np.float32)
    X, Y = np.meshgrid(x, y)              # [ny, nx]
    Zf = zf[:, None, None]                # [nz, 1, 1]
    z_km = z_min_km + Zf * (z_max_km - z_min_km)

    missing = np.zeros((nz, ny, nx), dtype=bool)
    if key == "qlcs":
        # Bow-shaped leading convective line (curved south in the middle).
        bow_axis = 0.18 - 0.55 * (X ** 2) + 0.08 * X
        dist_line = np.abs(Y - bow_axis)
        line = np.exp(-(dist_line / 0.045) ** 2)
        # Trailing stratiform region to the north/west behind the bow.
        behind = np.clip((Y - bow_axis), 0.0, 1.0)
        strat = np.exp(-(behind / 0.42) ** 2) * np.clip(0.55 - 0.35 * np.abs(X), 0.0, 1.0)
        # Convective depth falls off with height.
        depth_line = np.exp(-(np.clip(Zf - 0.05, 0.0, 1.0) / 0.55) ** 2)
        depth_strat = np.exp(-(np.clip(Zf - 0.0, 0.0, 1.0) / 0.28) ** 2)
        dbz = 68.0 * line[None, :, :] * depth_line + 34.0 * strat[None, :, :] * depth_strat
        anvil = 18.0 * np.exp(-((Y - bow_axis) / 0.28) ** 2) * np.exp(-((Zf - 0.35) / 0.20) ** 2)
        dbz = np.maximum(dbz, anvil * np.ones_like(X)[None, :, :])
        dbz = dbz - 6.0 + 2.5 * np.sin(X * 5.0)[None, :, :]
        echo = dbz >= 8.0
        # Rear-inflow jet (strong inbound behind the line) and bow apex shear.
        rw = np.exp(-(((X) / 0.55) ** 2)) * np.exp(-((np.clip(Y - bow_axis, -0.6, 0.8)) / 0.35) ** 2)
        vel = (-42.0 * rw * np.exp(-((Zf - 0.22) / 0.24) ** 2)
               + 26.0 * line * np.exp(-((Zf - 0.18) / 0.30) ** 2)
               + 10.0 * np.tanh(X / 0.25) * rw)
        cc = 0.985 - 0.10 * line * np.exp(-((Zf - 0.16) / 0.16) ** 2)
        zdr = 1.2 + 2.4 * line * np.exp(-((Zf - 0.12) / 0.20) ** 2) - 0.5 * strat
        kdp = 0.15 + 4.2 * line * np.exp(-((Zf - 0.12) / 0.18) ** 2)
    else:
        # Winter mixed precipitation: stratiform shield with a melting layer.
        shield = np.exp(-((X / 0.72) ** 2 + ((Y - 0.1) / 0.58) ** 2))
        depth = np.exp(-(np.clip(Zf - 0.04, 0.0, 1.0) / 0.46) ** 2)
        bright_band = np.exp(-((z_km - 3.1) / 0.42) ** 2)
        dbz = (12.0 + 20.0 * bright_band + 7.0 * np.exp(-(z_km / 1.8) ** 2)) * shield[None, :, :] * depth
        dbz = dbz - 3.0
        echo = dbz >= 6.0
        vel = 18.0 * shield * np.sin(Zf * 2.2) - 6.0
        # Above the melting layer: dry snow (low ZDR, high CC). Below: rain
        # (higher ZDR, reduced CC in the melting layer).
        below = (z_km < 2.6).astype(np.float32)
        melting = np.exp(-((z_km - 3.0) / 0.55) ** 2)
        cc = 0.995 - 0.16 * melting + 0.0 * below
        zdr = 0.15 + 1.35 * below + 1.0 * melting
        kdp = 0.02 + 0.55 * below + 0.45 * melting
        cc = cc * np.ones_like(X)[None, :, :]
        zdr = zdr * np.ones_like(X)[None, :, :]
        kdp = kdp * np.ones_like(X)[None, :, :]
        vel = vel * np.ones_like(X)[None, :, :] * (echo.astype(np.float32)[None, :, :] if False else 1.0)

    dbz = np.where(echo, np.clip(dbz, 4.0, 72.0), np.nan).astype(np.float32)
    missing = ~np.isfinite(dbz)
    quality = np.where(missing, QUALITY_NONE, QUALITY_GATE).astype(np.uint8)
    # Gate metadata mirrors live radial measurements.
    gate_az = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    gate_rng = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    gate_sw = np.full((nz, ny, nx), -1, dtype=np.int16)
    zs, ys, xs = np.nonzero(~missing)
    if zs.size:
        gate_az[~missing] = (np.degrees(np.arctan2(X[ys, xs], Y[ys, xs])) + 360.0) % 360.0
        gate_rng[~missing] = np.sqrt(X[ys, xs] ** 2 + Y[ys, xs] ** 2) * 44.0
        gate_sw[~missing] = np.minimum(4, (zs * 5 // max(1, nz))).astype(np.int16)

    safe_dbz = np.where(np.isfinite(dbz), dbz, -np.inf)
    has = np.any(np.isfinite(dbz), axis=0)
    best_z = np.argmax(safe_dbz, axis=0)
    comp = np.full((ny, nx), np.nan, dtype=np.float32)
    comp_q = np.zeros((ny, nx), dtype=np.uint8)
    comp_s = np.full((ny, nx), -1, dtype=np.int16)
    cys, cxs = np.nonzero(has)
    if cys.size:
        zz = best_z[cys, cxs]
        comp[cys, cxs] = dbz[zz, cys, cxs]
        comp_q[cys, cxs] = QUALITY_GATE
        comp_s[cys, cxs] = gate_sw[zz, cys, cxs]

    et_kft = np.full((ny, nx), np.nan, dtype=np.float32)
    vil = np.zeros((ny, nx), dtype=np.float32)
    if cys.size:
        # Echo top: highest level with >= 18 dBZ, in kft.
        strong = np.isfinite(dbz) & (dbz >= 18.0)
        has_top = np.any(strong, axis=0)
        top_z = nz - 1 - np.argmax(strong[::-1], axis=0)
        heights_km = z_min_km + top_z * (z_max_km - z_min_km) / max(1, nz - 1)
        et_kft = np.where(has_top, heights_km * 3.28084, 0.0).astype(np.float32)
        # VIL: crude column integral (kg/m²) of reflectivity.
        z_step_m = (z_max_km - z_min_km) * 1000.0 / max(1, nz - 1)
        z_vals = np.where(np.isfinite(dbz), dbz, 0.0)
        vil = (3.44e-6 * np.power(np.maximum(z_vals, 0.0), 2.0) * z_step_m).sum(axis=0).astype(np.float32)

    # Hydrometeor class index 0..10 (0 none, 3 rain, 4 snow, 5 big drops).
    hc = np.zeros((nz, ny, nx), dtype=np.float32)
    if key == "winter":
        hc = np.where(z_km >= 3.4, 4.0, np.where(z_km >= 2.5, 5.0, 3.0)) * np.ones_like(X)[None, :, :]
    else:
        hc = np.where(dbz >= 50.0, 6.0, np.where(dbz >= 30.0, 3.0, 4.0)) * np.ones_like(X)[None, :, :]
    hc = np.where(missing, 0.0, hc).astype(np.float32)

    when = utcnow().replace(microsecond=0)
    fid = frame_id or f"synthetic-{key}-001"
    prov = DataProvenance(
        source_id=fid, source="MIST synthetic test volume", product=f"synthetic {key} regime",
        coverage="44 km synthetic grid", units="dBZ", valid_time=when, fetch_time=when,
        mode="sample", attribution="Synthetic fixture — not real observations",
        notes="Synthetic storm volume for automated testing and demos; never presented as live data.",
    )
    sweeps = [
        RadarSweep(index=i, elevation_deg=0.5 + i * 1.1, gate_width_km=0.25,
                   first_gate_km=2.125, max_range_km=230.0)
        for i in range(4)
    ]
    scan = RadarScan(
        frame_id=fid, station="KSYN", lat=0.5 * (lat_min + lat_max),
        lon=0.5 * (lon_min + lon_max), elevation_m=350.0, scan_time=when,
        volume_id=fid, product="reflectivity", mode="sample", sweeps=sweeps,
        source_ids=[fid], provenance=prov, vcp=212, is_live=False,
    )
    volume = DerivedVolume(
        scan=scan, frame_id=fid, lat_min=lat_min, lat_max=lat_max,
        lon_min=lon_min, lon_max=lon_max, z_min_km=z_min_km, z_max_km=z_max_km,
        nx=nx, ny=ny, nz=nz, dx_km=dx_km, dy_km=dx_km,
        dz_km=(z_max_km - z_min_km) / max(1, nz - 1),
        dbz=dbz, quality=quality, gate_azimuth_deg=gate_az, gate_range_km=gate_rng,
        gate_sweep=gate_sw, composite_dbz=comp, composite_quality=comp_q,
        composite_source_sweep=comp_s, method=f"synthetic {key} storm regime builder",
    )
    # Extra product fields for dual-field rendering and tests.
    velocity = np.where(echo, np.clip(vel, -80.0, 80.0), np.nan).astype(np.float32)
    cc_arr = np.where(echo, np.clip(cc, 0.2, 1.02), np.nan).astype(np.float32)
    zdr_arr = np.where(echo, np.clip(zdr, -4.0, 8.0), np.nan).astype(np.float32)
    kdp_arr = np.where(echo, np.clip(kdp, -2.0, 7.0), np.nan).astype(np.float32)
    setattr(volume, "regime", key)
    setattr(volume, "velocity", velocity)
    setattr(volume, "cc", cc_arr)
    setattr(volume, "zdr", zdr_arr)
    setattr(volume, "kdp", kdp_arr)
    setattr(volume, "et", np.where(np.isfinite(dbz), et_kft[None, :, :], np.nan).astype(np.float32))
    setattr(volume, "vil", np.where(np.isfinite(dbz), vil[None, :, :], np.nan).astype(np.float32))
    setattr(volume, "hc", hc)

    if product:
        from ..contracts import RadarProduct

        prod = RadarProduct.from_value(product)
        field = {
            RadarProduct.REF: "dbz", RadarProduct.VEL: "velocity", RadarProduct.SRV: "velocity",
            RadarProduct.CC: "cc", RadarProduct.ZDR: "zdr", RadarProduct.KDP: "kdp",
            RadarProduct.ET: "et", RadarProduct.VIL: "vil", RadarProduct.HC: "hc",
        }[prod]
        arr = np.asarray(getattr(volume, field), dtype=np.float32)
        if prod == RadarProduct.SRV:
            arr = (arr - np.nanmean(arr)).astype(np.float32) if np.any(np.isfinite(arr)) else arr
        vol = DerivedVolume(
            scan=scan, frame_id=volume.frame_id, lat_min=lat_min, lat_max=lat_max,
            lon_min=lon_min, lon_max=lon_max, z_min_km=z_min_km, z_max_km=z_max_km,
            nx=nx, ny=ny, nz=nz, dx_km=dx_km, dy_km=dx_km, dz_km=volume.dz_km,
            dbz=arr, quality=quality.copy(), gate_azimuth_deg=gate_az.copy(),
            gate_range_km=gate_rng.copy(), gate_sweep=gate_sw.copy(),
            composite_dbz=comp.copy(), composite_quality=comp_q.copy(),
            composite_source_sweep=comp_s.copy(), method=volume.method,
        )
        vol.scan.product = "velocity" if prod == RadarProduct.VEL else "reflectivity"
        setattr(vol, "regime", key)
        for attr in ("velocity", "cc", "zdr", "kdp", "et", "vil", "hc"):
            val = getattr(volume, attr)
            setattr(vol, attr, arr.copy() if attr == field else val)
        return vol
    return volume


def synthetic_bow_echo_volume(**kwargs) -> DerivedVolume:
    """Convenience wrapper for the QLCS bow-echo synthetic volume."""
    return build_synthetic_volume("qlcs", **kwargs)


def synthetic_bright_band_volume(**kwargs) -> DerivedVolume:
    """Convenience wrapper for the winter bright-band synthetic volume."""
    return build_synthetic_volume("winter", **kwargs)


__all__ = [
    "DEFAULT_PACK_DIR", "StormPack", "build_synthetic_volume", "format_frame_time",
    "grid_latlon", "sample_composite", "sample_grid_latlon", "sample_volume",
    "synthetic_bow_echo_volume", "synthetic_bright_band_volume", "synthetic_regimes",
]
