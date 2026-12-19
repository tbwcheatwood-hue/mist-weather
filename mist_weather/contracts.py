"""Shared, UI-independent contracts for MIST.

Units are fixed here once:
  * temperatures: degrees Fahrenheit (``*_f``), unit label ``temperature_unit``
  * wind: miles per hour (``*_mph``)
  * pressure: inches of mercury (``pressure_inhg``)
  * visibility: statute miles (``visibility_mi``)
  * precipitation probability: percent 0..100
  * radar reflectivity: dBZ
  * radar range and grid spacing: kilometres
  * heights: kilometres above mean sea level (MSL), unless named ``agl``
  * timestamps: timezone-aware UTC ``datetime``; localise only in the UI
  * missing values: ``None`` for scalar fields, NaN plus a quality mask for arrays

Missing is never zero. A quality mask travels with every radar array.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# Radar quality codes. 0 means unknown space, NOT clear air.
QUALITY_NONE = 0
QUALITY_GATE = 1
QUALITY_GRIDDED = 2

QUALITY_LABELS = {
    QUALITY_NONE: "Outside coverage",
    QUALITY_GATE: "Measured at radar gate",
    QUALITY_GRIDDED: "Estimated by gridding",
}


@dataclass(frozen=True)
class Place:
    id: str
    name: str
    region: str
    lat: float
    lon: float
    timezone: str | None = None
    kind: str = "city"          # "city" or "sample"
    sample: bool = False        # True only for fixture-backed sample places

    @property
    def label(self) -> str:
        return f"{self.name}, {self.region}" if self.region else self.name


@dataclass
class DataProvenance:
    source_id: str
    source: str
    product: str
    coverage: str
    units: str
    valid_time: datetime | None
    fetch_time: datetime | None
    mode: str = "live"          # live | cached | sample | replay
    issue_time: datetime | None = None
    url: str = ""
    attribution: str = ""
    notes: str = ""


@dataclass
class FeedStatus:
    """Freshness and availability of one independent feed."""

    state: str = "unavailable"  # loading | fresh | stale | unavailable | sample | replay
    fetched_at: datetime | None = None
    valid_at: datetime | None = None
    detail: str = ""
    url: str = ""

    @property
    def is_available(self) -> bool:
        return self.state in {"fresh", "stale", "sample", "replay"}


@dataclass
class HourlyPeriod:
    start: datetime
    end: datetime
    temperature_f: float | None
    temperature_unit: str = "°F"
    pop_percent: float | None = None
    wind_speed_mph: float | None = None
    wind_speed_text: str = ""
    wind_gust_mph: float | None = None
    dewpoint_f: float | None = None
    humidity_percent: float | None = None
    feels_like_f: float | None = None
    feels_like_basis: str = ""
    short_forecast: str = ""
    is_daytime: bool = True
    source_id: str = ""

    @property
    def key(self) -> str:
        return self.start.astimezone().isoformat()


@dataclass
class DailyPeriod:
    name: str
    start: datetime
    end: datetime
    temperature_f: float | None
    temperature_unit: str = "°F"
    pop_percent: float | None = None
    wind_speed_mph: float | None = None
    wind_speed_text: str = ""
    wind_gust_mph: float | None = None
    short_forecast: str = ""
    detailed_forecast: str = ""
    is_daytime: bool = True
    source_id: str = ""


@dataclass
class Observation:
    station_id: str
    station_name: str
    timestamp: datetime
    text_description: str = ""
    temperature_f: float | None = None
    wind_speed_mph: float | None = None
    wind_gust_mph: float | None = None
    dewpoint_f: float | None = None
    humidity_percent: float | None = None
    pressure_inhg: float | None = None
    visibility_mi: float | None = None
    feels_like_f: float | None = None
    feels_like_basis: str = ""
    lat: float | None = None
    lon: float | None = None
    source_id: str = ""


@dataclass
class WeatherSnapshot:
    location: Place
    timezone: str
    units: str = "imperial"
    mode: str = "live"          # live | cached | sample
    hourly: list[HourlyPeriod] = field(default_factory=list)
    daily: list[DailyPeriod] = field(default_factory=list)
    current: Observation | None = None
    forecast_status: FeedStatus = field(default_factory=FeedStatus)
    observation_status: FeedStatus = field(default_factory=FeedStatus)
    provenance: list[DataProvenance] = field(default_factory=list)
    fetched_at: datetime | None = None


@dataclass
class OfficialAlert:
    id: str
    event: str
    status: str = "Actual"              # Actual | Exercise | Test | Draft | System
    message_type: str = "Alert"         # Alert | Update | Cancel
    severity: str = "Unknown"
    certainty: str = "Unknown"
    urgency: str = "Unknown"
    headline: str = ""
    description: str = ""
    instruction: str = ""
    sender_name: str = ""
    area_desc: str = ""
    issued: datetime | None = None      # sent / issue time
    effective: datetime | None = None
    onset: datetime | None = None
    expires: datetime | None = None
    ends: datetime | None = None
    references: list[dict[str, Any]] = field(default_factory=list)
    geometry: dict[str, Any] | None = None
    source_id: str = ""
    url: str = ""
    lifecycle: str = "active"           # active | updated | cancelled | expired | historical_replay


@dataclass
class AlertFeed:
    state: str = "unavailable"  # loading | active | none | unavailable | sample | replay
    alerts: list[OfficialAlert] = field(default_factory=list)
    fetched_at: datetime | None = None
    valid_at: datetime | None = None
    detail: str = ""
    url: str = ""
    provenance: DataProvenance | None = None

    def current_alerts(self) -> list[OfficialAlert]:
        """Alerts that may be called current. Replay is never current."""
        if self.state not in {"active", "sample"}:
            return []
        return [a for a in self.alerts if a.lifecycle in {"active", "updated"}]


@dataclass(frozen=True)
class RadarFrameRef:
    frame_id: str
    time: datetime | None
    label: str
    missing: bool = False
    source_id: str = ""
    reason: str = ""


@dataclass
class TimelineCursor:
    """One shared time cursor for Radar Room, Storm Lab and the Today desk."""

    mode: str = "replay"
    frames: list[RadarFrameRef] = field(default_factory=list)
    index: int = -1

    def current(self) -> RadarFrameRef | None:
        if 0 <= self.index < len(self.frames):
            return self.frames[self.index]
        return None

    def current_time(self) -> datetime | None:
        ref = self.current()
        return ref.time if ref else None

    def present_indices(self) -> list[int]:
        return [i for i, f in enumerate(self.frames) if not f.missing]

    def step(self, delta: int, *, land_on_present: bool = True) -> int:
        if not self.frames:
            return self.index
        if land_on_present:
            present = self.present_indices()
            if not present:
                return self.index
            if self.index in present:
                pos = present.index(self.index)
            else:
                pos = min(range(len(present)), key=lambda p: abs(present[p] - self.index))
            self.index = present[max(0, min(len(present) - 1, pos + delta))]
            return self.index
        self.index = max(0, min(len(self.frames) - 1, self.index + delta))
        return self.index

    def all_indices_step(self, delta: int) -> int:
        """Step through every slot, including an explicit missing slot."""
        return self.step(delta, land_on_present=False)

    def set_index(self, index: int) -> int:
        if self.frames:
            self.index = max(0, min(len(self.frames) - 1, int(index)))
        return self.index


@dataclass
class RadarSweep:
    index: int
    elevation_deg: float
    gate_width_km: float
    first_gate_km: float
    max_range_km: float


@dataclass
class RadarScan:
    frame_id: str
    station: str
    lat: float
    lon: float
    elevation_m: float
    scan_time: datetime
    volume_id: str
    product: str = "reflectivity"
    mode: str = "replay"
    sweeps: list[RadarSweep] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    provenance: DataProvenance | None = None


@dataclass
class VolumeSample:
    lat: float
    lon: float
    z_km: float
    dbz: float | None
    quality: str                # measured_gate | estimated_gridding | outside_coverage
    quality_label: str
    derivation: str
    source_id: str
    frame_id: str
    scan_time: datetime | None
    sweep_index: int | None = None
    elevation_deg: float | None = None
    azimuth_deg: float | None = None
    range_km: float | None = None
    gate_width_km: float | None = None
    contributing_scan: str = ""
    in_grid: bool = True


@dataclass
class DerivedVolume:
    """A gridded reflectivity volume derived from one radar scan.

    Array layout is ``[z, y, x]``: z increases upward, y increases north,
    x increases east. ``quality`` uses QUALITY_* codes. NaN in ``dbz`` marks
    missing data and is always paired with ``quality == QUALITY_NONE``.
    """

    scan: RadarScan
    frame_id: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    z_min_km: float
    z_max_km: float
    nx: int
    ny: int
    nz: int
    dx_km: float
    dy_km: float
    dz_km: float
    dbz: Any                    # np.ndarray float32 [nz, ny, nx]
    quality: Any                # np.ndarray uint8 [nz, ny, nx]
    gate_azimuth_deg: Any       # np.ndarray float32 [nz, ny, nx], NaN when none
    gate_range_km: Any          # np.ndarray float32 [nz, ny, nx], NaN when none
    gate_sweep: Any             # np.ndarray int16 [nz, ny, nx], -1 when none
    composite_dbz: Any          # np.ndarray float32 [ny, nx]
    composite_quality: Any      # np.ndarray uint8 [ny, nx]
    composite_source_sweep: Any # np.ndarray int16 [ny, nx]
    method: str = "nearest-gate splat onto a regular lat/lon/height grid"
