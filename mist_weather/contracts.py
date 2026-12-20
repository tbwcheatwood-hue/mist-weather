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
from enum import Enum
from typing import Any, Callable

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
    supplemental: "SupplementalMetrics | None" = None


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
    vcp: int | None = None
    is_live: bool = False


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


# ---------------------------------------------------------------------------
# Phase 0 frozen contracts for the live daily-driver upgrade (v0.2.0).
# Existing names above remain backward compatible; new fields have defaults.
# ---------------------------------------------------------------------------


class AppMode(str, Enum):
    """Top-level operating mode. LIVE is the default; REPLAY is explicit demo/replay."""

    LIVE = "live"
    REPLAY = "replay"

    @classmethod
    def from_value(cls, value: "AppMode | str | None") -> "AppMode":
        if isinstance(value, cls):
            return value
        text = str(value or "").strip().lower()
        if text in {"replay", "demo", "sample"}:
            return cls.REPLAY
        return cls.LIVE


@dataclass(frozen=True)
class RadarSite:
    """One WSR-88D site from the bundled lookup table, optionally with offsets."""

    station_id: str
    name: str
    lat: float
    lon: float
    elevation_m: float = 0.0
    state: str = ""
    distance_km: float | None = None
    bearing_deg: float | None = None


@dataclass
class SavedLocation:
    """A user location persisted in AppConfig, with its nearest radar sites."""

    id: str
    name: str
    region: str = ""
    lat: float = 0.0
    lon: float = 0.0
    timezone: str = ""
    nearest_radars: list[RadarSite] = field(default_factory=list)
    is_home: bool = False
    is_sample: bool = False
    zip_code: str = ""
    pinned: bool = True
    order: int = 0

    @property
    def label(self) -> str:
        return f"{self.name}, {self.region}" if self.region else self.name

    @property
    def state(self) -> str:
        """Alias kept for UI code that calls the region a state."""
        return self.region

    def to_place(self) -> Place:
        kind = "sample" if self.is_sample else "city"
        return Place(
            id=self.id, name=self.name, region=self.region, lat=self.lat, lon=self.lon,
            timezone=self.timezone or None, kind=kind, sample=self.is_sample,
        )

    @classmethod
    def from_place(cls, place: Place, *, order: int = 0) -> "SavedLocation":
        return cls(
            id=place.id, name=place.name, region=place.region, lat=place.lat, lon=place.lon,
            timezone=place.timezone or "", is_sample=place.sample, order=order,
            is_home=place.id == "denver-co",
        )


@dataclass
class SupplementalMetrics:
    """Keyless Open-Meteo enrichment. Units are explicit in the field names."""

    us_aqi: int | None = None
    pm25: float | None = None              # micrograms per cubic metre (PM2.5)
    ozone: float | None = None             # micrograms per cubic metre (O3)
    uv_index: float | None = None
    sunrise: str | None = None             # ISO-8601 timestamp
    sunset: str | None = None              # ISO-8601 timestamp
    daylight_duration: int | None = None   # seconds
    precip_24h_in: float | None = None
    precip_48h_in: float | None = None
    source_tag: str = "open-meteo"
    source_url: str = "https://open-meteo.com/"
    valid_date: str = ""
    fetched_at: datetime | None = None
    stale: bool = False
    detail: str = ""


@dataclass(frozen=True)
class DryWindowPreset:
    """User-editable outdoor window constraints. None means the factor is unconstrained."""

    name: str
    max_precip_prob: float = 30.0
    max_wind_mph: float | None = None
    min_temp_f: float | None = None
    max_temp_f: float | None = None
    min_duration_hours: int = 2


DEFAULT_DRY_WINDOW_PRESETS: tuple[DryWindowPreset, ...] = (
    DryWindowPreset("Yard / Mowing", max_precip_prob=20.0, max_wind_mph=15.0, min_temp_f=50.0, max_temp_f=95.0, min_duration_hours=2),
    DryWindowPreset("Dog Walk", max_precip_prob=25.0, max_wind_mph=20.0, min_temp_f=20.0, max_temp_f=95.0, min_duration_hours=1),
    DryWindowPreset("Commute", max_precip_prob=30.0, max_wind_mph=25.0, min_temp_f=15.0, max_temp_f=100.0, min_duration_hours=1),
    DryWindowPreset("Outdoor Project / Grilling", max_precip_prob=15.0, max_wind_mph=12.0, min_temp_f=45.0, max_temp_f=95.0, min_duration_hours=2),
)


def default_dry_window_presets() -> list[DryWindowPreset]:
    return list(DEFAULT_DRY_WINDOW_PRESETS)


@dataclass
class LiveRadarTileFrame:
    """One timestamped live or nowcast radar composite frame for Radar Room."""

    frame_id: str
    timestamp: datetime | None = None
    url_template: str = ""
    source: str = ""                 # e.g. rainviewer | iem
    label: str = ""
    layer: str = "reflectivity"
    is_forecast: bool = False
    host: str = ""
    tile_size: int = 256
    attribution: str = ""


@dataclass
class LiveVolumeScan:
    """A live NEXRAD volume in the same voxel grid contract as replayed volumes."""

    volume: DerivedVolume
    station_id: str
    vcp: int | None
    scan_time: datetime
    is_live: bool = True
    site_name: str = ""
    source_key: str = ""
    source_url: str = ""
    is_fallback_composite: bool = False
    status: str = "ok"
    detail: str = ""

    @property
    def frame_id(self) -> str:
        return self.volume.frame_id

    @property
    def scan(self) -> RadarScan:
        return self.volume.scan


@dataclass
class AIStreamChunk:
    """Token/stream event from a local or LAN model server worker."""

    kind: str = "token"             # token | done | error | status
    text: str = ""
    done: bool = False
    error: str = ""
    provider: str = ""
    model: str = ""
    index: int = 0


DEFAULT_AI_BASE_URLS: dict[str, str] = {
    "ollama": "http://127.0.0.1:11434",
    "lm_studio": "http://127.0.0.1:1234/v1",
    "llama_server": "http://127.0.0.1:8080/v1",
    "vllm": "http://127.0.0.1:8000/v1",
    "openai_compatible": "http://127.0.0.1:8000/v1",
}

_AI_PROVIDER_ALIASES = {
    "lmstudio": "lm_studio",
    "lm-studio": "lm_studio",
    "lm studio": "lm_studio",
    "llama-server": "llama_server",
    "llama.cpp": "llama_server",
    "llamacpp": "llama_server",
    "openai": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "openai compatible": "openai_compatible",
}


def normalize_ai_provider(provider: str | None) -> str:
    text = str(provider or "ollama").strip().lower()
    text = _AI_PROVIDER_ALIASES.get(text, text)
    return text if text in DEFAULT_AI_BASE_URLS else "ollama"


def default_ai_base_url(provider: str | None) -> str:
    return DEFAULT_AI_BASE_URLS[normalize_ai_provider(provider)]


@dataclass
class AIEndpointConfig:
    """One configurable AI endpoint. Public internet hosts are rejected by ai/base.py.

    Allowed destinations are loopback, RFC1918 LAN addresses, Tailscale
    (100.64.0.0/10 or *.ts.net) and mDNS (*.local) hosts only.
    """

    provider: str = "ollama"
    base_url: str = ""
    model: str = ""
    timeout: float = 30.0
    stream_callback: Callable[[AIStreamChunk], None] | None = None

    def resolved_base_url(self) -> str:
        return (self.base_url or "").strip().rstrip("/") or default_ai_base_url(self.provider)

    @property
    def normalized_provider(self) -> str:
        return normalize_ai_provider(self.provider)


@dataclass
class AppConfig:
    """Persisted user configuration (config.json v2), with safe defaults."""

    version: int = 2
    saved_locations: list[SavedLocation] = field(default_factory=list)
    home_location_id: str = ""
    active_location_id: str = ""
    units: str = "imperial"
    temperature_unit: str = "F"        # F | C
    wind_unit: str = "mph"             # mph | km/h | m/s
    pressure_unit: str = "inHg"        # inHg | hPa
    distance_unit: str = "mi"          # mi | km
    precip_unit: str = "in"            # in | mm
    poll_alerts_seconds: int = 120
    poll_radar_seconds: int = 300
    poll_forecast_seconds: int = 600
    offline: bool = False
    ai_enabled: bool = False
    ai_provider: str = "ollama"
    ai_base_url: str = ""
    ai_model: str = ""
    ai_timeout: float = 30.0
    tray_enabled: bool = True
    minimize_to_tray: bool = False
    close_to_tray: bool = False
    notify_watch: bool = True
    notify_warning: bool = True
    notify_advisories: bool = False
    notify_forecast: bool = True
    notify_forecast_rain: bool = True
    notify_forecast_wind: bool = True
    notify_forecast_temp: bool = True
    notify_forecast_storm: bool = True
    dry_window_presets: list[DryWindowPreset] = field(default_factory=default_dry_window_presets)
    active_dry_window_preset: str = "Yard / Mowing"
    window_geometry: str = ""           # base64 Qt saveGeometry() payload
    window_width: int = 1500
    window_height: int = 950
    window_x: int = -1
    window_y: int = -1
    window_maximized: bool = False
    last_place_id: str = ""
    auto_locate: bool = True
    notify_radius_miles: float = 25.0
    theme: str = "obsidian"
    radar_loop_speed: float = 1.0

    def ai_endpoint(self) -> AIEndpointConfig:
        return AIEndpointConfig(
            provider=self.ai_provider, base_url=self.ai_base_url, model=self.ai_model,
            timeout=self.ai_timeout,
        )


@dataclass
class ForecastNotice:
    """One deterministic, forecast-derived heads-up notice for a saved place.

    Forecast notices are not official NWS warnings. They come only from the
    forecast periods MIST fetched; missing values never count as dry or calm.
    """

    key: str
    kind: str                     # rain_onset | wind_shift | temperature_drop | storm_risk
    headline: str
    detail: str
    severity: str = "info"        # info | caution | warning
    place_id: str = ""
    place_name: str = ""
    valid_time: datetime | None = None
    fetched_at: datetime | None = None
    source: str = ""
    mode: str = "live"


# ---------------------------------------------------------------------------
# Phase 0 frozen contracts for the atmospheric/tactical upgrade (v0.2.0).
# Shared by Storm Lab, Radar Room, Today, providers and AI tools. All fields
# have defaults so older tests and callers remain backward compatible.
# ---------------------------------------------------------------------------


@dataclass
class LightningStrike:
    """One recent lightning strike inside the active radar range."""

    strike_id: str = ""
    lat: float = 0.0
    lon: float = 0.0
    timestamp_utc: datetime | None = None
    age_seconds: float = 0.0
    is_replay: bool = False


@dataclass
class StormCellTrack:
    """One tracked convective cell with motion vector and forecast cone."""

    cell_id: str = ""
    centroid_lat: float = 0.0
    centroid_lon: float = 0.0
    peak_dbz: float = 0.0
    echo_top_km: float = 0.0
    speed_mph: float = 0.0
    heading_deg: float = 0.0
    track_points: list[tuple[float, float, float]] = field(default_factory=list)
    cone_polygon: list[tuple[float, float]] = field(default_factory=list)
    eta_minutes: float | None = None
    closest_approach_nm: float | None = None


@dataclass
class SpcOutlookPolygon:
    """One official NOAA SPC convective outlook risk polygon."""

    day: int = 1
    product: str = "cat"          # cat | torn | hail | wind
    label: str = ""               # TSTM, MRGL, SLGT, ENH, MDT, HIGH or probability %
    risk_rank: int = 0
    stroke_hex: str = "#6ee7b7"
    fill_hex: str = "#6ee7b7"
    rings: list[list[tuple[float, float]]] = field(default_factory=list)
    valid_utc: str = ""
    expire_utc: str = ""


@dataclass
class SpcLocationRisk:
    """SPC outlook risk summary for the active user location."""

    day1_label: str | None = None
    day1_rank: int = 0
    day2_label: str | None = None
    active_prob_tags: list[str] = field(default_factory=list)


# Frozen AppState surface for the live upgrade (implemented in state.py):
#   attributes: config, app_mode, saved_locations, radar_sites, supplemental,
#               live_radar_frames, live_radar_status, live_volume, live_volume_status
#   signals:    locationsChanged(), configChanged(), appModeChanged(object),
#               liveRadarChanged(), liveVolumeChanged(), pollingStatus(str),
#               alertNotification(object, str)   # (OfficialAlert, change kind)
#   methods:    search_places(query, callback), add_saved_location(loc),
#               remove_saved_location(id), switch_location(id),
#               set_home_location(id), reorder_locations(ids), set_app_mode(mode),
#               refresh_alerts(), refresh_radar(), set_ai_config(enabled, provider,
#               model, base_url=""), set_ai_endpoint(AIEndpointConfig)
#
# Frozen radar module surface (implemented in radar/live_tiles.py and
# radar/live_nexrad.py):
#   live_tiles:   fetch_live_radar_frames(session=None, now=None, cache=None, limit=...)
#                 -> list[LiveRadarTileFrame]
#                 fetch_radar_tile_bytes(frame, x, y, z, session=None, cache=None) -> bytes
#                 fetch_basemap_tile_bytes(x, y, z, session=None, cache=None) -> bytes
#   live_nexrad:  find_latest_level2_key(station_id, *, now=None, session=None, timeout=...)
#                 -> tuple[str, str, datetime]   # (key, https url, scan UTC time)
#                 fetch_live_volume(station_id, *, cache_dir=None, session=None, timeout=...) -> LiveVolumeScan
#                 decode_level2_bytes(data, station_id, *, is_live=True, ...) -> LiveVolumeScan
