"""Application state, background workers and the one shared timeline cursor."""
from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal

from . import config as config_mod
from .ai.base import DeskAnswer, DeskRequest
from .ai.desk import WeatherDesk
from .ai.lmstudio import LMStudioAdapter
from .ai.ollama import OllamaAdapter
from .contracts import (
    AIEndpointConfig,
    AIStreamChunk,
    AlertFeed,
    DryWindowPreset,
    AppConfig,
    AppMode,
    DerivedVolume,
    AmbientLayerState,
    ChunkAssemblyState,
    LightningStrike,
    OfficialAlert,
    Place,
    RadarProduct,
    RadarSite,
    RhiSlice,
    RhiTransect,
    SavedLocation,
    SpcLocationRisk,
    SpcLsr,
    SpcMesoDiscussion,
    SpcOutlookDay,
    SpcOutlookPolygon,
    SpcWatch,
    SplitPaneState,
    StormCellTrack,
    SupplementalMetrics,
    TimelineCursor,
    WatchImpact,
    WeatherSnapshot,
    default_ai_base_url,
    normalize_ai_provider,
)
from .providers.cache import MistCache
from .providers.nws import NWSProvider, WeatherBundle
from .providers.places import (
    ALL_PLACES,
    SAMPLE_PLACE,
    GeocodeError,
    list_places,
    nearest_radar_sites,
    search_places as _geocode_search_places,
)
from .radar.pack import StormPack
from .util import format_age, utcnow

WORKSPACES = ("today", "radar", "storm")
_UNCONFIGURED_PLACE = Place("unconfigured", "No location selected", "", 0.0, 0.0, "UTC")
SPC_REFRESH_INTERVAL_MS = 15 * 60 * 1000
LIGHTNING_POLL_INTERVAL_MS = 500


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
# Keep in-flight workers and their signal objects alive while their thread runs,
# even if a short-lived AppState is collected (e.g. tests switching windows).
_ACTIVE_WORKERS: set["_Worker"] = set()


class _WorkerSignals(QObject):
    done = Signal(object)
    error = Signal(str)


class _Worker(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = _WorkerSignals()

    def run(self):
        try:
            result = self.fn()
        except Exception as exc:  # noqa: BLE001 - reported to the UI on the main thread
            try:
                self.signals.error.emit(str(exc))
            except RuntimeError:
                pass
        else:
            try:
                self.signals.done.emit(result)
            except RuntimeError:
                pass


class AppState(QObject):
    """UI-independent state for the main window and all four workspaces."""

    snapshotChanged = Signal()
    supplementalChanged = Signal()
    alertsChanged = Signal()
    cursorChanged = Signal()
    selectionChanged = Signal()
    sliceChanged = Signal()
    weatherBusy = Signal(bool, str)
    aiBusy = Signal(bool)
    aiAnswer = Signal(object)
    aiError = Signal(str)
    aiTestResult = Signal(bool, str)
    aiStreamChunk = Signal(object)
    offlineChanged = Signal(bool)
    playingChanged = Signal(bool)
    workspaceChanged = Signal(str)
    presentationChanged = Signal(bool)
    aiConfigChanged = Signal()
    periodFocusChanged = Signal(str)
    statusMessage = Signal(str)
    settingsChanged = Signal()
    # ---- frozen live-upgrade signals ----
    locationsChanged = Signal()
    configChanged = Signal()
    appModeChanged = Signal(object)
    liveRadarChanged = Signal()
    liveVolumeChanged = Signal()
    archiveVolumeChanged = Signal()
    pollingStatus = Signal(str)
    alertNotification = Signal(object, str)
    forecastNotification = Signal(object, str)
    stormCellsChanged = Signal()
    lightningChanged = Signal()
    spcChanged = Signal()
    rhiTransectChanged = Signal(object)
    rhiSliceChanged = Signal(object)
    splitPaneChanged = Signal()
    chunkStateChanged = Signal()
    ambientChanged = Signal()
    watchImpactsChanged = Signal()
    alertHistoryChanged = Signal()
    autoLocationChanged = Signal()
    # Internal: worker completions are emitted from pool threads and delivered
    # to AppState's main thread before user callbacks touch state or widgets.
    _workerDone = Signal(object, object)
    _workerError = Signal(object, str)

    PLAY_INTERVAL_MS = 750

    def __init__(self, *, home: str | Path | None = None, offline: bool | None = None,
                 place_id: str | None = None, parent=None, config_path: str | Path | None = None,
                 mode: AppMode | str | None = None, replay: bool = False):
        super().__init__(parent)
        self._home = Path(home).expanduser() if home is not None else None
        self.cache = MistCache(home=home)
        self._config_lock = threading.RLock()
        if config_path is not None:
            self.config_path: Path | None = Path(config_path).expanduser()
        elif self._home is not None:
            # Tests and isolated runs keep config next to their temp home.
            self.config_path = self._home / "config.json"
        else:
            self.config_path = None
        self.config: AppConfig = config_mod.load_config(self.config_path)
        self.saved_locations: list[SavedLocation] = list(self.config.saved_locations)
        # No built-in/sample city list: only saved and active locations exist.
        self.places: list[Place] = []
        self._merge_saved_into_places()

        saved_offline = bool(self.config.offline) or bool(self.cache.get_setting("offline", False))
        if offline is None:
            env_off = os.environ.get("MIST_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
            runtime_offline = bool(env_off or saved_offline)
        else:
            # A launch flag (for example --offline) applies to this run only.
            runtime_offline = bool(offline)
        self.offline = runtime_offline
        # Keep the saved setting unless the user toggles Offline in the UI.
        self.config.offline = saved_offline
        self.provider = NWSProvider(self.cache, offline=self.offline)
        self.pack = StormPack(max_cached=6)
        self.cursor: TimelineCursor = self.pack.make_cursor()
        self.place, self.location_configured = self._initial_place(place_id)
        self._explicit_place = bool(place_id or os.environ.get("MIST_PLACE"))
        from .analysis.alert_history import load_history, summarize_history
        self._history_path = self.cache.cache_dir() / "alert_history.json"
        self.alert_history: list[dict] = load_history(self._history_path)
        self.alert_trends: dict = summarize_history(self.alert_history)
        self.auto_location_status = ""
        saved_mode = self.cache.get_setting("app_mode", AppMode.LIVE.value)
        env_mode = os.environ.get("MIST_MODE", "").strip()
        env_replay = os.environ.get("MIST_REPLAY", "").strip().lower() in {"1", "true", "yes", "on"}
        if replay or env_replay:
            chosen_mode = AppMode.REPLAY
        elif mode is not None:
            chosen_mode = AppMode.from_value(mode)
        elif env_mode:
            chosen_mode = AppMode.from_value(env_mode)
        elif self.place.sample:
            # Explicit sample place selections are replay/sample sessions.
            chosen_mode = AppMode.REPLAY
        elif self.config.saved_locations and not self.config.offline:
            chosen_mode = AppMode.LIVE
        else:
            chosen_mode = AppMode.from_value(saved_mode)
        if self.place.sample and chosen_mode == AppMode.LIVE:
            # A fixture city can never be a LIVE session, even with an explicit mode.
            chosen_mode = AppMode.REPLAY
        self.app_mode: AppMode = chosen_mode
        self.radar_sites: list[RadarSite] = []
        if self.location_configured:
            self.radar_sites = nearest_radar_sites(self.place.lat, self.place.lon, limit=3)

        self.snapshot: WeatherSnapshot | None = None
        self.supplemental: SupplementalMetrics | None = None
        self.alerts: AlertFeed | None = None
        self.weather_loading = False
        self.weather_error = ""
        self._weather_token = 0
        self._alerts_token = 0
        self._radar_token = 0
        self._ai_token = 0
        self._workers: set[_Worker] = set()
        self._worker_callbacks: dict[_Worker, tuple] = {}
        self._workerDone.connect(self._finish_worker)
        self._workerError.connect(self._fail_worker)
        self._desk: WeatherDesk | None = None
        self._seen_alerts: dict[str, list[OfficialAlert]] = {}
        self._place_snapshots: dict[str, WeatherSnapshot] = {}
        from .analysis.forecast_alerts import ForecastNoticeTracker
        self._forecast_tracker = ForecastNoticeTracker()
        self._saved_forecast_token = 0

        # Live radar / volume placeholders; radar modules populate via refresh_radar().
        self.live_radar_frames: list[Any] = []
        self.live_radar_status = "Not fetched"
        self.live_volume: Any | None = None
        self.live_volume_status = "Not fetched"
        self.live_volume_product = "reflectivity"
        self.archive_volume: Any | None = None
        self.archive_status = "Not fetched"
        self._archive_token = 0

        # Severe-tactical streams shared by Storm Lab, Radar Room, Today and AI.
        self.storm_cells: list[StormCellTrack] = []
        self.lightning_strikes: list[LightningStrike] = []
        self.spc_polygons: list[SpcOutlookPolygon] = []
        self.spc_location_risk: SpcLocationRisk | None = None
        self.spc_risk: SpcLocationRisk | None = None
        self.spc_day = 1
        self.spc_product = "cat"
        self.spc_status = "Not fetched"
        self.spc_outlooks: list[SpcOutlookDay] = []
        self.spc_mds: list[SpcMesoDiscussion] = []
        self.spc_watches: list[SpcWatch] = []
        self.spc_lsrs: list[SpcLsr] = []
        self.afd: dict | None = None
        self.watch_impacts: list[WatchImpact] = []
        # Radar Room / Storm Lab shared state.
        self.radar_product: RadarProduct = RadarProduct.from_value(getattr(self.config, "radar_product", "REF"))
        self.split_pane = SplitPaneState(
            enabled=bool(getattr(self.config, "split_pane_enabled", False)),
            left_product=str(getattr(self.config, "split_left_product", "REF") or "REF"),
            right_product=str(getattr(self.config, "split_right_product", "SRV") or "SRV"),
        )
        self.rhi_transect: RhiTransect | None = None
        self.rhi_slice: RhiSlice | None = None
        self.chunk_state = ChunkAssemblyState()
        self.ambient = AmbientLayerState()
        self.ambient.satellite.layer = str(getattr(self.config, "satellite_layer", "none") or "none")
        self.ambient.satellite.bucket = "noaa-goes19"
        self.ambient.mrms.enabled = bool(getattr(self.config, "mrms_enabled", True))
        self._spc_token = 0
        self._spc_place_id = ""
        self._cell_tracker: Any | None = None
        self._cell_tracker_key = ""
        self._cell_tracker_place_id = ""
        self._lightning_feed: Any | None = None
        self._lightning_place_id = ""
        self._lightning_signature: tuple = ()
        self._lightning_timer = QTimer(self)
        self._lightning_timer.setInterval(LIGHTNING_POLL_INTERVAL_MS)
        self._lightning_timer.timeout.connect(self._poll_lightning)
        self._spc_timer = QTimer(self)
        self._spc_timer.setInterval(SPC_REFRESH_INTERVAL_MS)
        self._spc_timer.timeout.connect(self.refresh_spc)
        self._tactical_shutdown = False
        try:
            self.cursorChanged.connect(self._on_cursor_tactical)
        except Exception:
            pass

        self.ai_enabled = bool(self.config.ai_enabled or self.cache.get_setting("ai_enabled", False))
        self.ai_provider = normalize_ai_provider(self.config.ai_provider or self.cache.get_setting("ai_provider", "ollama"))
        self.ai_base_url = str(self.config.ai_base_url or self.cache.get_setting("ai_base_url", "") or "")
        self.ai_model = str(self.config.ai_model or self.cache.get_setting("ai_model", "") or "")
        self.ai_timeout = float(self.config.ai_timeout or 30.0)
        self.config.ai_enabled = self.ai_enabled
        self.config.ai_provider = self.ai_provider
        self.config.ai_base_url = self.ai_base_url
        self.config.ai_model = self.ai_model
        self.config.ai_timeout = self.ai_timeout
        self.last_answer: DeskAnswer | None = None
        self.highlight_period_keys: set[str] = set()
        self.selected_period_key: str = ""
        self.selection: dict | None = None
        self.workspace = "today"
        self.presentation = False
        self.playing = False
        self.reduce_motion = os.environ.get("MIST_REDUCE_MOTION", "").lower() in {"1", "true", "yes"} or bool(
            self.cache.get_setting("reduce_motion", False)
        )
        self.accessible_palette = os.environ.get("MIST_ACCESSIBLE_PALETTE", "").lower() in {"1", "true", "yes"} or bool(
            self.cache.get_setting("accessible_palette", False)
        )
        default_lat = 35.3395
        self.slice_fraction = max(0.0, min(1.0, (default_lat - self.pack.grid["lat_min"]) /
                                             (self.pack.grid["lat_max"] - self.pack.grid["lat_min"])))

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(self.PLAY_INTERVAL_MS)
        self._play_timer.timeout.connect(self._advance_playback)
        self._persist_config(emit=False)

    # ---- setup helpers ------------------------------------------------
    def _merge_saved_into_places(self) -> None:
        seen = {p.id for p in self.places}
        for loc in self.saved_locations:
            if loc.id not in seen:
                self.places.append(loc.to_place())
                seen.add(loc.id)

    def _place_from_saved(self, loc: SavedLocation) -> Place:
        return loc.to_place()

    def _initial_place(self, place_id: str | None) -> tuple[Place, bool]:
        explicit = place_id or os.environ.get("MIST_PLACE")
        if explicit:
            for p in self.places:
                if p.id == explicit:
                    return p, True
            for loc in self.saved_locations:
                if loc.id == explicit:
                    return self._place_from_saved(loc), True
            for p in ALL_PLACES:
                if p.id == explicit:
                    return p, True
            return _UNCONFIGURED_PLACE, False
        if not self.saved_locations:
            return _UNCONFIGURED_PLACE, False
        by_id = {loc.id: loc for loc in self.saved_locations}
        wanted = self.config.active_location_id or self.config.home_location_id or self.config.last_place_id
        if wanted in by_id:
            return self._place_from_saved(by_id[wanted]), True
        home = next((loc for loc in self.saved_locations if loc.is_home), None)
        return self._place_from_saved(home or self.saved_locations[0]), True

    def _run(self, fn, on_done, on_error=None) -> None:
        worker = _Worker(fn)
        self._workers.add(worker)
        _ACTIVE_WORKERS.add(worker)
        self._worker_callbacks[worker] = (on_done, on_error)
        # Lambdas only emit a queued AppState signal; callbacks run on the
        # thread that owns AppState (the GUI thread), never on the pool thread.
        worker.signals.done.connect(lambda result, w=worker: self._workerDone.emit(w, result))
        worker.signals.error.connect(lambda message, w=worker: self._workerError.emit(w, message))
        QThreadPool.globalInstance().start(worker)

    def _finish_worker(self, worker, result) -> None:
        callbacks = self._worker_callbacks.pop(worker, None)
        self._workers.discard(worker)
        _ACTIVE_WORKERS.discard(worker)
        if callbacks is None:
            return
        on_done, _on_error = callbacks
        on_done(result)

    def _fail_worker(self, worker, message) -> None:
        callbacks = self._worker_callbacks.pop(worker, None)
        self._workers.discard(worker)
        _ACTIVE_WORKERS.discard(worker)
        if callbacks is None:
            return
        _on_done, on_error = callbacks
        if on_error is not None:
            on_error(message)
        else:
            self.statusMessage.emit(f"Background task failed: {message}")

    def _warm_pack(self) -> None:
        def work():
            for ref in self.pack.frames:
                if not ref.missing:
                    self.pack.load_frame(ref.frame_id)
            return True
        self._run(work, lambda _res: None, lambda _msg: None)

    # ---- config persistence -------------------------------------------
    def _persist_config(self, *, emit: bool = True) -> None:
        self.config.saved_locations = list(self.saved_locations)
        with self._config_lock:
            try:
                config_mod.save_config(self.config, self.config_path)
            except OSError as exc:
                if emit:
                    self.statusMessage.emit(f"Could not save settings: {exc}")
                return
        if emit:
            self.configChanged.emit()

    def persist_config(self) -> None:
        """Public helper for UI settings and window geometry saves."""
        self._persist_config(emit=True)

    # ---- weather loading ---------------------------------------------
    def _auto_locate_allowed(self) -> bool:
        if bool(getattr(self.config, "auto_locate", True)) is False:
            return False
        if self.offline or self.app_mode != AppMode.LIVE or self._explicit_place:
            return False
        if _env_flag("MIST_DISABLE_POLLING") or _env_flag("MIST_DISABLE_GEOLOCATE"):
            return False
        if "PYTEST_CURRENT_TEST" in os.environ:
            return False
        return True

    def redetect_location(self) -> None:
        """Detect the current city from the public IP and switch to it."""
        if self.offline:
            self.statusMessage.emit("Current-location detection needs a network connection.")
            return
        self.auto_location_status = "detecting"
        self.statusMessage.emit("Detecting current location…")
        cache = self.cache

        def work():
            from .providers.geolocate import detect_current_location
            return detect_current_location(cache=cache, timeout=5.0)

        def done(loc):
            self.auto_location_status = getattr(loc, "label", "found")
            existing = next((x for x in self.saved_locations if x.id == getattr(loc, "id", "")), None)
            try:
                if existing is None:
                    self.add_saved_location(loc)
                lid = getattr(loc, "id", "")
                if any(x.id == lid for x in self.saved_locations):
                    self.switch_location(lid)
                else:
                    self.load_place(loc.to_place() if hasattr(loc, "to_place") else loc)
                self.statusMessage.emit(f"Current location detected: {getattr(loc, 'label', loc)}.")
                self.autoLocationChanged.emit()
            except Exception:
                pass

        def failed(message):
            self.auto_location_status = "unavailable"
            self.autoLocationChanged.emit()
            if self.location_configured:
                self.load_place(self.place)
            else:
                self.weatherBusy.emit(False, "")
                self.statusMessage.emit("Could not detect current location. Search for a city or US ZIP code.")

        self._run(work, done, failed)

    def start(self) -> None:
        if self._auto_locate_allowed():
            self.redetect_location()
            return
        if not self.location_configured:
            self.weatherBusy.emit(False, "")
            self.statusMessage.emit("No saved location yet. Search for a city or US ZIP code to begin.")
            self.locationsChanged.emit()
            return
        self.load_place(self.place)

    # ---- severe-tactical live streams ---------------------------------
    def _tactical_live_allowed(self, *, lightning: bool = False, spc: bool = False) -> bool:
        """Gate background live feeds so offline/tests never touch the network."""
        if self._tactical_shutdown or self.offline or not self.location_configured:
            return False
        if _env_flag("MIST_DISABLE_POLLING"):
            return False
        if lightning and _env_flag("MIST_DISABLE_LIVE_RADAR"):
            return False
        if spc and _env_flag("MIST_DISABLE_SPC"):
            return False
        place = getattr(self, "place", None)
        if place is None or bool(getattr(place, "sample", False)):
            return False
        return True

    def _ensure_lightning_feed(self):
        if self._lightning_feed is None:
            try:
                from .radar.lightning import LightningFeed
            except Exception:
                return None
            enabled = self._tactical_live_allowed(lightning=True) and self.app_mode == AppMode.LIVE
            self._lightning_feed = LightningFeed(mode=self.app_mode, enabled=enabled)
        feed = self._lightning_feed
        feed.set_mode(self.app_mode)
        return feed

    def _configure_live_feeds(self) -> None:
        if self._tactical_shutdown:
            return
        place = self.place
        lat = float(getattr(place, "lat", 0.0) or 0.0) if self.location_configured else None
        lon = float(getattr(place, "lon", 0.0) or 0.0) if self.location_configured else None
        site = self.radar_sites[0].station_id if self.radar_sites else ""
        feed = self._ensure_lightning_feed()
        if feed is not None:
            feed.set_center(lat, lon)
            feed.set_radar_id(site or "KTLX")
            if self.app_mode == AppMode.REPLAY:
                if self._lightning_timer.isActive():
                    self._lightning_timer.stop()
            elif self._tactical_live_allowed(lightning=True):
                feed.enabled = True
                feed.start()
                if not self._lightning_timer.isActive():
                    self._lightning_timer.start()
            else:
                feed.enabled = False
                feed.stop(timeout=0.2)
                if self._lightning_timer.isActive():
                    self._lightning_timer.stop()
            self._lightning_place_id = place.id if self.location_configured else ""
        if self._tactical_live_allowed(spc=True) and self.app_mode == AppMode.LIVE:
            if not self._spc_timer.isActive():
                self._spc_timer.start()
            if self._spc_place_id != place.id or not self.spc_polygons:
                self.refresh_spc()
        else:
            if self._spc_timer.isActive():
                self._spc_timer.stop()

    def refresh_spc(self) -> None:
        """Fetch keyless NOAA SPC outlooks and compute the location risk summary."""
        if self._tactical_shutdown or not self._tactical_live_allowed(spc=True):
            return
        if self.app_mode != AppMode.LIVE:
            return
        place = self.place
        self._spc_token += 1
        token = self._spc_token
        self._spc_place_id = place.id
        cache = self.cache
        offline = self.offline

        def work():
            from .providers.spc import SpcProvider
            provider = SpcProvider(cache=cache, offline=offline)
            day1 = provider.fetch_layer(1, "cat")
            probs = {prod: provider.fetch_layer(1, prod) for prod in ("torn", "hail", "wind")}
            day2 = provider.fetch_layer(2, "cat")
            extras: dict[str, Any] = {}
            try:
                extras = {
                    "outlooks": provider.fetch_all_outlooks(offline=offline),
                    "mds": provider.fetch_mesoscale_discussions(offline=offline),
                    "watches": provider.fetch_watches(offline=offline),
                    "lsrs": provider.fetch_local_storm_reports(offline=offline),
                }
            except Exception:
                extras = {}
            afd = None
            try:
                afd = NWSProvider(cache=cache, offline=offline).fetch_afd(place, offline=offline)
            except Exception:
                afd = None
            return day1, probs, day2, extras, afd

        def done(result):
            if token != self._spc_token or self._tactical_shutdown:
                return
            if place is not self.place or place.id != self.place.id:
                return
            from .providers.spc import location_risk
            day1, probs, day2, extras, afd = result
            self.spc_polygons = list(day1 or [])
            self.spc_day = 1
            self.spc_product = "cat"
            combined: list[SpcOutlookPolygon] = list(day1 or [])
            for prod_polys in (probs or {}).values():
                combined.extend(prod_polys or [])
            combined.extend(day2 or [])
            try:
                risk = location_risk(combined, float(place.lat), float(place.lon))
            except Exception:
                risk = SpcLocationRisk()
            self.spc_location_risk = risk if (risk.day1_label or risk.day2_label or risk.active_prob_tags) else None
            self.spc_risk = self.spc_location_risk
            if extras:
                self.spc_outlooks = list(extras.get("outlooks") or [])
                self.spc_mds = list(extras.get("mds") or [])
                self.spc_watches = list(extras.get("watches") or [])
                self.spc_lsrs = list(extras.get("lsrs") or [])
            if isinstance(afd, dict):
                self.afd = afd
            self.spc_status = "ok" if (self.spc_polygons or self.spc_location_risk or self.spc_mds or self.spc_watches) else "unavailable"
            self.spcChanged.emit()

        def failed(message):
            if token != self._spc_token or self._tactical_shutdown:
                return
            self.spc_status = f"unavailable: {message}"

        self._run(work, done, failed)

    def _raise_lightning(self, strikes: list[LightningStrike], *, force: bool = False) -> None:
        sig = tuple((s.strike_id, int(s.age_seconds)) for s in strikes[-32:])
        if not force and sig == self._lightning_signature:
            # Still tick the timer when a flash pulse is alive so the GL view animates.
            feed = self._lightning_feed
            try:
                flashes = feed.active_flashes() if feed is not None else []
            except Exception:
                flashes = []
            if not flashes:
                return
        self._lightning_signature = sig
        self.lightning_strikes = list(strikes)
        self.lightningChanged.emit()

    def _poll_lightning(self) -> None:
        if self._tactical_shutdown:
            return
        feed = self._lightning_feed
        if feed is None:
            return
        try:
            strikes = feed.snapshot()
        except Exception:
            return
        self._raise_lightning(strikes)

    def _apply_replay_tactical(self, volume=None) -> None:
        """Replay/tracked cells and replay-only discharges for the current frame."""
        vol = volume if volume is not None else self.frame_volume()
        if vol is None:
            return
        cur = self.cursor.current() if hasattr(self.cursor, "current") else None
        scan_time = getattr(cur, "time", None) if cur is not None else None
        self._update_cells_from_volume(vol, scan_time=scan_time)
        feed = self._ensure_lightning_feed()
        if feed is not None and self.app_mode == AppMode.REPLAY:
            try:
                feed.set_center(float(self.place.lat), float(self.place.lon)) if self.location_configured else None
                feed.set_radar_id("KTLX")
                feed.set_replay_volume(vol)
                strikes = feed.snapshot()
            except Exception:
                strikes = []
            self.lightning_strikes = list(strikes)
            self._lightning_signature = tuple((s.strike_id, int(s.age_seconds)) for s in strikes[-32:])
            self.lightningChanged.emit()
        elif feed is not None:
            try:
                feed.set_replay_volume(None)
            except Exception:
                pass

    def _on_cursor_tactical(self) -> None:
        if self._tactical_shutdown:
            return
        if self.app_mode == AppMode.REPLAY:
            self._apply_replay_tactical()

    def _update_cells_from_volume(self, volume, *, scan_time=None) -> None:
        if volume is None:
            changed = bool(self.storm_cells)
            self.storm_cells = []
            self._recompute_watch_impacts()
            if changed:
                self.stormCellsChanged.emit()
            return
        site = self.radar_sites[0].station_id if self.radar_sites else ""
        if not site:
            try:
                scan = getattr(volume, "scan", None)
                site = str(getattr(scan, "station", "") or getattr(volume, "station", "") or "KTLX")
            except Exception:
                site = "KTLX"
        try:
            from .radar.storm_cells import StormCellTracker
            location = ((float(self.place.lat), float(self.place.lon))
                        if self.location_configured else None)
            if self._cell_tracker is None or self._cell_tracker_key != site or self._cell_tracker_place_id != self.place.id:
                self._cell_tracker = StormCellTracker(site or "KTLX")
                self._cell_tracker_key = site or "KTLX"
                self._cell_tracker_place_id = self.place.id
            cells = self._cell_tracker.update(volume, scan_time=scan_time, location=location)
        except Exception:
            cells = []
        cells = list(cells or [])
        sig = tuple((c.cell_id, round(float(c.peak_dbz or 0), 1), round(float(c.centroid_lat or 0), 3),
                     round(float(c.centroid_lon or 0), 3)) for c in cells)
        old = tuple((c.cell_id, round(float(c.peak_dbz or 0), 1), round(float(c.centroid_lat or 0), 3),
                     round(float(c.centroid_lon or 0), 3)) for c in self.storm_cells)
        self.storm_cells = cells
        self._recompute_watch_impacts()
        if sig != old:
            self.stormCellsChanged.emit()

    def shutdown_live_feeds(self) -> None:
        """Stop background tactical timers/threads when the window closes."""
        self._tactical_shutdown = True
        self._spc_token += 1
        for timer in (getattr(self, "_lightning_timer", None), getattr(self, "_spc_timer", None)):
            try:
                if timer is not None:
                    timer.stop()
            except Exception:
                pass
        feed = self._lightning_feed
        if feed is not None:
            try:
                feed.stop(timeout=0.3)
            except Exception:
                pass
        self._lightning_feed = None

    def _ensure_saved_location(self, place: Place) -> None:
        if place.sample or not place.id:
            return
        if any(loc.id == place.id for loc in self.saved_locations):
            self._set_config_active(place.id)
            return
        loc = SavedLocation.from_place(place, order=len(self.saved_locations))
        loc.nearest_radars = nearest_radar_sites(place.lat, place.lon, limit=3)
        if not loc.timezone and place.timezone:
            loc.timezone = place.timezone
        if not self.config.home_location_id and not self.saved_locations:
            loc.is_home = True
            self.config.home_location_id = loc.id
        self.saved_locations.append(loc)
        self.places.append(place)
        self._set_config_active(place.id)
        self._persist_config(emit=True)
        self.locationsChanged.emit()

    def _set_config_active(self, location_id: str) -> None:
        self.config.active_location_id = location_id
        self.config.last_place_id = location_id
        for loc in self.saved_locations:
            if loc.id == location_id and loc.is_home is False and self.config.home_location_id == location_id:
                loc.is_home = True
        self.cache.set_setting("last_place_id", location_id)

    def _clear_severe_streams(self) -> None:
        """Clear place-specific severe/tactical state before loading or on empty home."""
        changed_spc = bool(
            self.spc_polygons or self.spc_location_risk is not None or self.spc_risk is not None
            or self.spc_outlooks or self.spc_mds or self.spc_watches or self.spc_lsrs
            or self.afd is not None
        )
        self.spc_polygons = []
        self.spc_location_risk = None
        self.spc_risk = None
        self.spc_outlooks = []
        self.spc_mds = []
        self.spc_watches = []
        self.spc_lsrs = []
        self.afd = None
        self._spc_place_id = ""
        self.spc_status = "Not fetched"
        removed_cells = bool(self.storm_cells)
        self.storm_cells = []
        if removed_cells:
            self.stormCellsChanged.emit()
        self._recompute_watch_impacts()
        if changed_spc:
            self.spcChanged.emit()

    def _recompute_watch_impacts(self) -> None:
        """Recompute watch-list ETA impacts from current cells and saved pins."""
        if not hasattr(self, "watch_impacts"):
            return
        cells = list(self.storm_cells or [])
        impacts: list[WatchImpact] = []
        if cells:
            try:
                from .radar.storm_cells import compute_watch_impacts
                impacts = list(compute_watch_impacts(cells, self.saved_locations) or [])
            except Exception:
                impacts = []

        def _sig(items):
            return tuple((w.cell_id, w.location_id,
                          None if w.eta_minutes is None else round(float(w.eta_minutes), 1),
                          None if w.closest_approach_km is None else round(float(w.closest_approach_km), 1))
                         for w in items)

        changed = _sig(impacts) != _sig(self.watch_impacts)
        self.watch_impacts = impacts
        if changed:
            self.watchImpactsChanged.emit()

    def _invalidate_live_radar(self) -> None:
        """Clear the place-specific live volume; global radar frames stay valid.

        IEM/MRMS radar frames are not tied to a location, so keeping them avoids a
        live radar outage on every location switch. The in-flight volume result
        is rejected by its place-id check.
        """
        if self.live_volume is not None or self.live_volume_status != "Not fetched":
            self.live_volume = None
            self.live_volume_status = "Not fetched"
            self.liveVolumeChanged.emit()
        self._archive_token += 1
        if self.archive_volume is not None or self.archive_status != "Not fetched":
            self.archive_volume = None
            self.archive_status = "Not fetched"
            self.archiveVolumeChanged.emit()

    def load_place(self, place: Place) -> None:
        """Load one location. Previous location data is cleared before loading."""
        self._weather_token += 1
        self._alerts_token += 1
        token = self._weather_token
        if place.sample and self.app_mode == AppMode.LIVE:
            self.app_mode = AppMode.REPLAY
            self.cache.set_setting("app_mode", AppMode.REPLAY.value)
            self.appModeChanged.emit(AppMode.REPLAY)
        self.place = place
        self.location_configured = bool(place.id) and place.id != "unconfigured"
        if self._cell_tracker_place_id != place.id or self._spc_place_id != place.id:
            if self._cell_tracker_place_id != place.id:
                self._cell_tracker = None
                self._cell_tracker_place_id = place.id
            self._clear_severe_streams()
        self.snapshot = None
        self.supplemental = None
        self.alerts = None
        self._invalidate_live_radar()
        self.weather_error = ""
        self.weather_loading = True
        self.last_answer = None
        self.highlight_period_keys = set()
        self.selected_period_key = ""
        self.radar_sites = nearest_radar_sites(place.lat, place.lon, limit=3) if self.location_configured else []
        if self.location_configured and not place.sample:
            was_active = self.config.active_location_id
            self._ensure_saved_location(place)
            self._set_config_active(place.id)
            if was_active != place.id:
                self._persist_config(emit=False)
        self.cache.set_setting("last_place_id", place.id)
        self.snapshotChanged.emit()
        self.supplementalChanged.emit()
        self.alertsChanged.emit()
        self.weatherBusy.emit(True, f"Loading {place.label}…")

        offline = self.offline
        self._run(
            lambda: self.provider.fetch_weather(place, offline=offline),
            lambda bundle: self._weather_done(token, place, bundle),
            lambda message: self._weather_failed(token, place, message),
        )
        try:
            self._configure_live_feeds()
            if self.app_mode == AppMode.REPLAY:
                self._apply_replay_tactical()
        except Exception:
            pass

    def _weather_done(self, token: int, place: Place, bundle: WeatherBundle) -> None:
        if token != self._weather_token or place.id != self.place.id:
            return
        self.snapshot = bundle.snapshot
        self.alerts = bundle.alerts
        self.supplemental = getattr(bundle.snapshot, "supplemental", None)
        self.weather_loading = False
        self.weather_error = ""
        self._saved_forecast_token += 1
        self.weatherBusy.emit(False, "")
        self.snapshotChanged.emit()
        self.supplementalChanged.emit()
        self.alertsChanged.emit()
        self._place_snapshots[place.id] = bundle.snapshot
        self._process_alert_lifecycle(place, bundle.alerts)
        self._process_forecast_notices(bundle.snapshot, place)
        self.refresh_saved_forecasts()
        if bundle.snapshot.mode == "sample":
            self.statusMessage.emit("Sample data loaded — not live weather.")
        else:
            self.statusMessage.emit(f"{place.label} loaded.")

    def _weather_failed(self, token: int, place: Place, message: str) -> None:
        if token != self._weather_token or place.id != self.place.id:
            return
        self.snapshot = None
        self.supplemental = None
        self.alerts = None
        self.weather_loading = False
        self.weather_error = message
        self.weatherBusy.emit(False, "")
        self.snapshotChanged.emit()
        self.supplementalChanged.emit()
        self.alertsChanged.emit()
        self.statusMessage.emit(f"Could not load {place.label}: {message}")

    def refresh(self) -> None:
        self.load_place(self.place)

    def set_offline(self, offline: bool) -> None:
        offline = bool(offline)
        if offline == self.offline:
            return
        self.offline = offline
        self.provider.offline = offline
        self.config.offline = offline
        self._saved_forecast_token += 1
        self.cache.set_setting("offline", offline)
        self._persist_config(emit=True)
        self.offlineChanged.emit(offline)
        self.statusMessage.emit("Offline mode on — cached weather and the offline storm pack only." if offline
                                else "Online mode on — refreshing weather feeds.")
        # Reload so feed state and age are honest for the new mode.
        if self.location_configured:
            self.load_place(self.place)

    # ---- saved locations CRUD and mode switching ---------------------
    def search_places(self, query: str, callback: Callable[[list[SavedLocation], str], None]) -> None:
        """Search live geocoding off the UI thread; callback(results, error)."""
        def done(results):
            try:
                callback(list(results), "")
            except Exception:
                pass

        def fail(message):
            try:
                callback([], str(message))
            except Exception:
                pass

        self._run(
            lambda: _geocode_search_places(query, cache=self.cache),
            done, fail,
        )

    def _normalize_saved_location(self, loc: SavedLocation | Place) -> SavedLocation:
        if isinstance(loc, SavedLocation):
            saved = loc
        else:
            saved = SavedLocation.from_place(loc, order=len(self.saved_locations))
        if saved.is_sample:
            raise ValueError("A sample place cannot be saved as a home location.")
        if not saved.nearest_radars:
            saved.nearest_radars = nearest_radar_sites(saved.lat, saved.lon, limit=3)
        if not saved.timezone:
            saved.timezone = ""
        return saved

    def add_saved_location(self, loc: SavedLocation | Place) -> SavedLocation:
        saved = self._normalize_saved_location(loc)
        existing = next((i for i, item in enumerate(self.saved_locations) if item.id == saved.id), None)
        if existing is None:
            saved.order = len(self.saved_locations)
            self.saved_locations.append(saved)
        else:
            saved.order = self.saved_locations[existing].order
            self.saved_locations[existing] = saved
        if not self.config.home_location_id:
            self.config.home_location_id = saved.id
            for item in self.saved_locations:
                item.is_home = item.id == saved.id
        self._merge_saved_into_places()
        self._persist_config(emit=True)
        self.locationsChanged.emit()
        self._recompute_watch_impacts()
        return saved

    def remove_saved_location(self, location_id: str) -> None:
        before = len(self.saved_locations)
        self.saved_locations = [loc for loc in self.saved_locations if loc.id != location_id]
        if len(self.saved_locations) == before:
            return
        try:
            self._forecast_tracker.forget_place(location_id)
        except Exception:
            pass
        for i, loc in enumerate(self.saved_locations):
            loc.order = i
        if self.config.home_location_id == location_id:
            self.config.home_location_id = self.saved_locations[0].id if self.saved_locations else ""
            for loc in self.saved_locations:
                loc.is_home = loc.id == self.config.home_location_id
        if self.config.active_location_id == location_id or self.place.id == location_id:
            if self.saved_locations:
                target = self.saved_locations[0]
                self.config.active_location_id = target.id
                self.config.last_place_id = target.id
                self._persist_config(emit=True)
                self.locationsChanged.emit()
                self._recompute_watch_impacts()
                self.switch_location(target.id)
                return
            # No saved locations left: explicit unconfigured first-run state.
            self._weather_token += 1
            self.place = _UNCONFIGURED_PLACE
            self.location_configured = False
            self.snapshot = None
            self.supplemental = None
            self.alerts = None
            self.radar_sites = []
            self.weather_loading = False
            self.live_volume = None
            self._archive_token += 1
            self.archive_volume = None
            self.archive_status = "Not fetched"
            self.archiveVolumeChanged.emit()
            self._clear_severe_streams()
            self.weather_error = ""
            self.config.active_location_id = ""
            self.config.last_place_id = ""
            self.cache.set_setting("last_place_id", "")
            self.snapshotChanged.emit()
            self.alertsChanged.emit()
            self.weatherBusy.emit(False, "")
        self._persist_config(emit=True)
        self.locationsChanged.emit()
        self._recompute_watch_impacts()

    def switch_location(self, location_id: str) -> None:
        loc = next((item for item in self.saved_locations if item.id == location_id), None)
        if loc is None:
            self.statusMessage.emit("That saved location no longer exists.")
            return
        if self.app_mode != AppMode.LIVE:
            self.app_mode = AppMode.LIVE
            self.cache.set_setting("app_mode", AppMode.LIVE.value)
            self.appModeChanged.emit(self.app_mode)
        self.config.active_location_id = loc.id
        self.config.last_place_id = loc.id
        self.load_place(loc.to_place())

    def set_home_location(self, location_id: str) -> None:
        if not any(loc.id == location_id for loc in self.saved_locations):
            return
        self.config.home_location_id = location_id
        for loc in self.saved_locations:
            loc.is_home = loc.id == location_id
        self._persist_config(emit=True)
        self.locationsChanged.emit()
        self._recompute_watch_impacts()

    def pin_location(self, location_id: str, pinned: bool = True) -> None:
        for loc in self.saved_locations:
            if loc.id == location_id:
                loc.pinned = bool(pinned)
                break
        else:
            return
        self.saved_locations.sort(key=lambda loc: (not loc.pinned, loc.order))
        for i, loc in enumerate(self.saved_locations):
            loc.order = i
        self._persist_config(emit=True)
        self.locationsChanged.emit()
        self._recompute_watch_impacts()

    def reorder_locations(self, location_ids: list[str]) -> None:
        order = {loc_id: i for i, loc_id in enumerate(location_ids)}
        self.saved_locations.sort(key=lambda loc: (order.get(loc.id, len(order)), loc.order))
        for i, loc in enumerate(self.saved_locations):
            loc.order = i
        self._persist_config(emit=True)
        self.locationsChanged.emit()
        self._recompute_watch_impacts()

    def set_app_mode(self, mode: AppMode | str) -> None:
        new_mode = AppMode.from_value(mode)
        if new_mode == self.app_mode:
            return
        self.app_mode = new_mode
        self._saved_forecast_token += 1
        self.cache.set_setting("app_mode", new_mode.value)
        feed = self._lightning_feed
        if feed is not None:
            try:
                feed.set_mode(new_mode)
            except Exception:
                pass
        if new_mode == AppMode.REPLAY:
            self._configure_live_feeds()
            self._apply_replay_tactical()
        else:
            self.lightning_strikes = []
            self._lightning_signature = ()
            self.lightningChanged.emit()
        self.appModeChanged.emit(new_mode)
        if new_mode == AppMode.LIVE:
            self._configure_live_feeds()
        if new_mode == AppMode.REPLAY:
            sample = SAMPLE_PLACE
            self.statusMessage.emit("Replay mode: fictional sample data, not live weather.")
            self.load_place(sample)
            return
        # LIVE: restore an active saved location; never keep the fixture city.
        by_id = {loc.id: loc for loc in self.saved_locations}
        target = by_id.get(self.config.active_location_id) or by_id.get(self.config.home_location_id)
        if target is None and self.saved_locations:
            target = self.saved_locations[0]
        if target is None:
            self._weather_token += 1
            self._alerts_token += 1
            self._invalidate_live_radar()
            self.place = _UNCONFIGURED_PLACE
            self.location_configured = False
            self.snapshot = None
            self.alerts = None
            self.supplemental = None
            self.weather_loading = False
            self.weather_error = ""
            self.last_answer = None
            self.radar_sites = []
            self._clear_severe_streams()
            self.snapshotChanged.emit()
            self.alertsChanged.emit()
            self.weatherBusy.emit(False, "")
            self.statusMessage.emit("Live mode — choose a location to load real weather.")
            return
        self.statusMessage.emit(f"Live mode: {target.label}.")
        self.load_place(target.to_place())

    # ---- background refresh + alert lifecycle ------------------------
    def refresh_alerts(self) -> None:
        if not self.location_configured:
            return
        self._alerts_token += 1
        token = self._alerts_token
        place = self.place
        offline = self.offline
        self.pollingStatus.emit(f"Refreshing alerts for {place.label}…")
        self._run(
            lambda: self.provider.fetch_alerts(place, offline=offline),
            lambda feed: self._alerts_done(token, place, feed),
            lambda message: self._alerts_failed(token, place, message),
        )

    def _alerts_done(self, token: int, place: Place, feed: AlertFeed) -> None:
        if token != self._alerts_token or place.id != self.place.id:
            return
        self.alerts = feed
        self.alertsChanged.emit()
        self._process_alert_lifecycle(place, feed)
        self.pollingStatus.emit(f"Alerts refreshed for {place.label} ({feed.state}).")

    def _alerts_failed(self, token: int, place: Place, message: str) -> None:
        if token != self._alerts_token or place.id != self.place.id:
            return
        self.pollingStatus.emit(f"Alert refresh failed for {place.label}: {message}")

    def _process_alert_lifecycle(self, place: Place, feed: AlertFeed | None) -> None:
        """Emit alertNotification(alert, kind) only for fresh LIVE alerts."""
        if feed is None or feed.state != "active":
            return
        if place.sample or place.id != self.place.id:
            return
        if self.app_mode != AppMode.LIVE or self.offline:
            return
        if feed.provenance is not None and feed.provenance.mode == "cached":
            return
        current = list(feed.current_alerts())
        previous = self._seen_alerts.get(place.id, [])
        changes: list[tuple[OfficialAlert, str]]
        try:
            from .analysis.alerts import diff_alert_lifecycles  # type: ignore
            changes = list(diff_alert_lifecycles(previous, current))
        except Exception:
            prev_by_id = {a.id: a for a in previous}
            cur_ids = {a.id for a in current}
            changes = [(a, "new") for a in current if a.id not in prev_by_id]
            changes += [(a, "cancelled") for a in previous if a.id not in cur_ids]
            for a in current:
                old = prev_by_id.get(a.id)
                if old is not None and old.severity != a.severity:
                    changes.append((a, "upgraded"))
        self._seen_alerts[place.id] = current
        # Persist every lifecycle change in local alert history for trends and weekly recaps.
        if changes:
            try:
                from .analysis.alert_history import append_events, save_history, summarize_history
                self.alert_history = append_events(self.alert_history, self.alert_history, changes)
                save_history(self._history_path, self.alert_history)
                self.alert_trends = summarize_history(self.alert_history)
                self.alertHistoryChanged.emit()
            except Exception:
                pass
        try:
            from .analysis.notify_rules import should_notify as _notify_rule
        except Exception:
            _notify_rule = None
        cfg = self.config
        for alert, kind in changes:
            if _notify_rule is not None and str(kind) != "cancelled":
                ok, _reason = _notify_rule(
                    alert, str(kind),
                    watch=bool(getattr(cfg, "notify_watch", True)),
                    warning=bool(getattr(cfg, "notify_warning", True)),
                    advisories=bool(getattr(cfg, "notify_advisories", False)),
                    radius_miles=getattr(cfg, "notify_radius_miles", 25.0),
                    place_lat=float(place.lat) if self.location_configured else None,
                    place_lon=float(place.lon) if self.location_configured else None,
                )
                if not ok:
                    continue
            self.alertNotification.emit(alert, str(kind))

    # ---- forecast-based notices (not official warnings) ---------------
    def _forecast_notifications_enabled(self) -> bool:
        cfg = self.config
        if not bool(getattr(cfg, "notify_forecast", True)):
            return False
        return any(bool(getattr(cfg, name, True)) for name in (
            "notify_forecast_rain", "notify_forecast_wind", "notify_forecast_temp", "notify_forecast_storm",
        ))

    def _process_forecast_notices(self, snapshot: WeatherSnapshot | None, place: Place | None = None,
                                  *, place_id: str = "") -> None:
        """Emit forecastNotification for new notices from one LIVE snapshot.

        Sample, replay, offline and cached-archive data never produce notices;
        the engine also filters those modes. Duplicate notices are suppressed
        by the tracker until they expire or the forecast hour passes.
        """
        if snapshot is None or self.app_mode != AppMode.LIVE or self.offline:
            return
        if not self._forecast_notifications_enabled():
            return
        pid = str(place_id or (place.id if place is not None else "")
                  or getattr(getattr(snapshot, "location", None), "id", "") or "")
        if not pid:
            return
        try:
            from .analysis.forecast_alerts import forecast_notices
            notices = forecast_notices(snapshot, config=self.config)
            fresh = self._forecast_tracker.new_notices(notices)
        except Exception:
            return
        if not fresh:
            return
        self._forecast_notices = list(getattr(self, "_forecast_notices", []) or []) + list(fresh)
        for notice in fresh:
            try:
                self.forecastNotification.emit(notice, pid)
            except RuntimeError:
                pass

    def refresh_saved_forecasts(self) -> None:
        """Fetch forecasts for saved places off-thread so notices cover them all.

        Only runs in online LIVE mode with forecast notices enabled. The active
        place is skipped because its own snapshot already produces notices.
        At most 8 saved places are checked per refresh. Failures for one place
        are skipped; no sample or invented data is used.
        """
        if self.app_mode != AppMode.LIVE or self.offline or not self.location_configured:
            return
        if not self._forecast_notifications_enabled():
            return
        targets = [
            loc for loc in self.saved_locations
            if loc.id != self.place.id and not loc.is_sample
        ][:8]
        if not targets:
            return
        self._saved_forecast_token += 1
        token = self._saved_forecast_token
        provider = self.provider

        def work():
            out: list[tuple[str, WeatherSnapshot]] = []
            for loc in targets:
                try:
                    bundle = provider.fetch_weather(loc.to_place(), offline=False)
                    snap = getattr(bundle, "snapshot", None)
                except Exception:
                    snap = None
                if snap is not None and getattr(snap, "mode", "") in {"live", "cached"}:
                    out.append((loc.id, snap))
            return out

        self._run(work, lambda results: self._saved_forecasts_done(token, results), lambda _msg: None)

    def _saved_forecasts_done(self, token: int, results: list[tuple[str, WeatherSnapshot]] | None) -> None:
        if token != self._saved_forecast_token:
            return
        if self.app_mode != AppMode.LIVE or self.offline:
            return
        saved_ids = {loc.id for loc in self.saved_locations}
        for loc_id, snap in results or []:
            if loc_id not in saved_ids or loc_id == self.place.id:
                continue
            self._place_snapshots[loc_id] = snap
            self._process_forecast_notices(snap, place_id=loc_id)

    def refresh_radar(self, product: str | None = None) -> None:
        """Refresh live 2D radar frames and the nearest station's live volume.

        ``product`` selects ``reflectivity`` (default/current) or ``velocity``
        for the live volume. Frames are always reflectivity tiles.
        """
        if not self.location_configured:
            return
        if product is not None:
            try:
                from .radar.live_nexrad import normalize_radar_product
                self.live_volume_product = normalize_radar_product(product)
            except Exception:
                pass
        self._radar_token += 1
        token = self._radar_token
        place = self.place
        site = self.radar_sites[0].station_id if self.radar_sites else ""
        cache = self.cache
        volume_product = self.live_volume_product

        def work_frames():
            from .radar import live_tiles  # lazy: added by the radar module
            return live_tiles.fetch_live_radar_frames(cache=cache)

        def frames_done(frames):
            if token != self._radar_token or place.id != self.place.id:
                return
            self.live_radar_frames = list(frames or [])
            self.live_radar_status = (f"{len(self.live_radar_frames)} frames" if self.live_radar_frames
                                      else "No live radar frames returned")
            self.liveRadarChanged.emit()
            self.pollingStatus.emit(f"Live radar refreshed for {place.label}: {self.live_radar_status}.")

        def frames_failed(message):
            if token != self._radar_token or place.id != self.place.id:
                return
            self.live_radar_frames = []
            self.live_radar_status = f"Live radar unavailable: {message}"
            self.liveRadarChanged.emit()
            self.pollingStatus.emit(self.live_radar_status)

        try:
            from .radar import live_tiles  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            frames_failed(str(exc))
        else:
            self._run(work_frames, frames_done, frames_failed)

        if site:
            def work_volume():
                from .radar import live_nexrad
                return live_nexrad.fetch_live_volume(
                    site, cache_dir=cache.cache_dir(), product=volume_product,
                )

            def volume_done(volume):
                if (token != self._radar_token or place.id != self.place.id
                        or volume_product != self.live_volume_product):
                    return
                self.live_volume = volume
                self.live_volume_status = getattr(volume, "detail", "") or getattr(volume, "status", "ok") or "ok"
                try:
                    vol = getattr(volume, "volume", volume)
                    scan_time = getattr(volume, "scan_time", None) or getattr(getattr(vol, "scan", None), "scan_time", None)
                    self._update_cells_from_volume(vol, scan_time=scan_time)
                except Exception:
                    pass
                self.liveVolumeChanged.emit()

            def volume_failed(message):
                if (token != self._radar_token or place.id != self.place.id
                        or volume_product != self.live_volume_product):
                    return
                self.live_volume = None
                label = "velocity " if volume_product == "velocity" else ""
                self.live_volume_status = f"Live {label}volume unavailable ({site}): {message}"
                self.liveVolumeChanged.emit()

            try:
                from .radar import live_nexrad  # noqa: F401
            except Exception as exc:  # noqa: BLE001
                volume_failed(str(exc))
            else:
                self._run(work_volume, volume_done, volume_failed)

    def load_archive_volume(self, station_id: str, key: str) -> None:
        """Load one historical Level II archive volume off the UI thread.

        Archived volumes are always historical replay (never live). Results carry
        their own token so stale station/key/place completions are discarded.
        """
        self._archive_token += 1
        token = self._archive_token
        station = str(station_id or "").strip().upper()
        archive_key = str(key or "").strip()
        place = self.place
        cache = self.cache
        site = next((s for s in self.radar_sites if s.station_id.upper() == station), None)
        self.archive_volume = None
        self.archive_status = f"Loading archived {station or 'radar'} scan…"
        self.archiveVolumeChanged.emit()

        def work():
            from .radar import archive
            return archive.fetch_archive_volume(
                station, archive_key, cache_dir=cache.cache_dir(), site=site,
            )

        def done(volume):
            if token != self._archive_token or place.id != self.place.id:
                return
            self.archive_volume = volume
            self.archive_status = getattr(volume, "detail", "") or "archived scan loaded"
            self.archiveVolumeChanged.emit()
            stamp = ""
            try:
                stamp = volume.scan_time.strftime("%Y-%m-%d %H:%M:%S UTC")
            except Exception:
                pass
            self.statusMessage.emit(f"Archived {station} scan loaded: {stamp} (historical replay, not live).")

        def failed(message):
            if token != self._archive_token or place.id != self.place.id:
                return
            self.archive_volume = None
            self.archive_status = f"Archive volume unavailable ({station}): {message}"
            self.archiveVolumeChanged.emit()
            self.statusMessage.emit(self.archive_status)

        try:
            from .radar import archive  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            failed(str(exc))
        else:
            self._run(work, done, failed)

    def clear_archive_volume(self) -> None:
        self._archive_token += 1
        if self.archive_volume is not None or self.archive_status != "Not fetched":
            self.archive_volume = None
            self.archive_status = "Not fetched"
            self.archiveVolumeChanged.emit()

    # ---- AI desk ------------------------------------------------------
    def ask(self, question: str) -> None:
        question = (question or "").strip()
        if not question:
            return
        self._ai_token += 1
        token = self._ai_token
        snap = self.snapshot
        alerts = self.alerts
        cursor = TimelineCursor(mode=self.cursor.mode, frames=list(self.cursor.frames), index=self.cursor.index)
        selection = dict(self.selection) if self.selection else None
        pack = self.pack
        known = [loc.label for loc in self.saved_locations] or [p.label for p in self.places]
        provider = self.ai_provider if self.ai_enabled else "none"
        model = self.ai_model if self.ai_enabled else ""
        now = utcnow()
        desk = WeatherDesk()
        self._desk = desk
        self.aiBusy.emit(True)

        preset = None
        try:
            preset = next((p for p in self.config.dry_window_presets
                           if p.name == self.config.active_dry_window_preset), None)
        except Exception:
            preset = None
        saved_snapshots = []
        for loc in self.saved_locations:
            cached_snap = self._place_snapshots.get(loc.id)
            if cached_snap is not None:
                saved_snapshots.append(cached_snap)
        if snap is not None and all(s.location.id != snap.location.id for s in saved_snapshots):
            saved_snapshots.append(snap)
        radar_summary = self._radar_summary()
        storm_cells = list(getattr(self, "storm_cells", []) or [])
        spc_risk = getattr(self, "spc_location_risk", None) or getattr(self, "spc_risk", None)
        lightning_count = len(getattr(self, "lightning_strikes", []) or [])

        def emit_chunk(chunk):
            if token != self._ai_token:
                return
            try:
                self.aiStreamChunk.emit(chunk)
            except RuntimeError:
                pass

        request = DeskRequest(
            question=question, snapshot=snap, alerts=alerts, cursor=cursor, pack=pack,
            selection=selection, now=now, provider=provider, model=model,
            timeout=self.ai_timeout, known_places=known,
            supplemental=(snap.supplemental if snap is not None and snap.supplemental is not None
                          else self.supplemental),
            saved_snapshots=saved_snapshots,
            radar_summary=radar_summary,
            storm_cells=storm_cells,
            spc_risk=spc_risk,
            lightning_count=lightning_count,
            alert_history=list(self.alert_history),
            spc_polygons=list(self.spc_polygons),
            watch_impacts=list(getattr(self, "watch_impacts", []) or []),
            spc_outlooks=list(getattr(self, "spc_outlooks", []) or []),
            spc_mds=list(getattr(self, "spc_mds", []) or []),
            spc_watches=list(getattr(self, "spc_watches", []) or []),
            spc_lsrs=list(getattr(self, "spc_lsrs", []) or []),
            afd=getattr(self, "afd", None),
            radar_status=self.radar_feed_status(),
            app_mode=self.app_mode.value,
            preset=preset,
            ai_base_url=self._ai_base_url(provider),
            stream_callback=emit_chunk,
        )
        answer_fn = getattr(desk, "answer_stream", None) or desk.answer
        self._run(
            lambda: answer_fn(request),
            lambda answer: self._answer_done(token, answer),
            lambda message: self._answer_failed(token, message),
        )

    def _radar_summary(self) -> dict:
        """Compact live-radar facts for grounded AI tools; never fabricates values."""
        if self.app_mode != AppMode.LIVE or self.offline:
            return {"available": False, "reason": "Historical replay/offline radar is not live radar."}
        lv = self.live_volume
        if lv is None:
            return {"available": False, "reason": self.live_volume_status or "Live radar has not been fetched."}
        try:
            vol = getattr(lv, "volume", lv)
            import numpy as np
            from .radar.pack import sample_composite
            comp = vol.composite_dbz
            finite = comp[np.isfinite(comp)]
            max_dbz = float(finite.max()) if finite.size else None
            cell_count = int(np.sum(comp >= 40.0))
            from .util import format_age
            scan_time = getattr(lv, "scan_time", None) or getattr(getattr(vol, "scan", None), "scan_time", None)
            age_s = max(0.0, (utcnow() - scan_time).total_seconds()) if scan_time else None
            stale = bool(age_s is not None and age_s > 900)
            nearest = None
            if self.location_configured:
                s = sample_composite(vol, self.place.lat, self.place.lon)
                nearest = {"dbz": s.dbz, "quality": s.quality, "quality_label": s.quality_label}
            cells = []
            if finite.size:
                iy, ix = np.unravel_index(int(np.nanargmax(comp)), comp.shape)
                from .radar.pack import grid_latlon
                lat, lon = grid_latlon(vol, int(iy), int(ix))
                cells.append({"dbz": max_dbz, "lat": round(float(lat), 4), "lon": round(float(lon), 4)})
            return {
                "available": True,
                "station": getattr(lv, "station_id", "") or getattr(getattr(vol, "scan", None), "station", ""),
                "scan_time": scan_time.isoformat() if scan_time else None,
                "mode": "live",
                "max_dbz": max_dbz,
                "cell_count": cell_count,
                "cells": cells,
                "nearest_cell": nearest,
                "source": "NOAA NEXRAD Level II",
                "stale": stale,
                "note": f"Live volume age {format_age(scan_time)}" if scan_time else "",
            }
        except Exception as exc:  # noqa: BLE001 - keep the desk deterministic
            return {"available": False, "reason": f"Live radar summary unavailable: {exc}"}

    def _answer_done(self, token: int, answer: DeskAnswer) -> None:
        if token != self._ai_token:
            return
        self._desk = None
        self.last_answer = answer
        self.aiBusy.emit(False)
        if answer.kind == "dry_window" and answer.highlight_period_keys:
            self.highlight_period_keys = set(answer.highlight_period_keys)
            self.selected_period_key = answer.highlight_period_keys[0]
        elif answer.kind == "alerts":
            self.highlight_period_keys = set()
            self.selected_period_key = ""
        if answer.kind == "gap" and answer.highlight_frame_id:
            self.set_cursor_frame(answer.highlight_frame_id)
        self.aiAnswer.emit(answer)

    def _answer_failed(self, token: int, message: str) -> None:
        if token != self._ai_token:
            return
        self._desk = None
        self.aiBusy.emit(False)
        self.aiError.emit(message)

    def cancel_ai(self) -> None:
        if self._desk is not None:
            self._desk.cancel()
        self._ai_token += 1
        self._desk = None
        self.aiBusy.emit(False)
        self.statusMessage.emit("Model request cancelled; deterministic data remains available.")

    def _ai_base_url(self, provider: str | None = None) -> str:
        prov = normalize_ai_provider(provider or self.ai_provider)
        if self.ai_base_url:
            return self.ai_base_url.rstrip("/")
        if prov == "ollama":
            return os.environ.get("MIST_OLLAMA_URL", default_ai_base_url("ollama")).rstrip("/")
        if prov == "lm_studio":
            return os.environ.get("MIST_LMSTUDIO_URL", default_ai_base_url("lm_studio")).rstrip("/")
        return default_ai_base_url(prov)

    def set_ai_config(self, enabled: bool, provider: str, model: str, base_url: str | None = None) -> None:
        self.ai_enabled = bool(enabled)
        self.ai_provider = normalize_ai_provider(provider)
        self.ai_model = (model or "").strip()
        if base_url is not None:
            self.ai_base_url = (base_url or "").strip().rstrip("/")
        self.config.ai_enabled = self.ai_enabled
        self.config.ai_provider = self.ai_provider
        self.config.ai_model = self.ai_model
        self.config.ai_base_url = self.ai_base_url
        self.cache.set_setting("ai_enabled", self.ai_enabled)
        self.cache.set_setting("ai_provider", self.ai_provider)
        self.cache.set_setting("ai_model", self.ai_model)
        self.cache.set_setting("ai_base_url", self.ai_base_url)
        self._persist_config(emit=True)
        self.aiConfigChanged.emit()
        self.statusMessage.emit(
            f"Local guide model on: {self.ai_provider} / {self.ai_model}" if self.ai_enabled
            else "Local guide model off — deterministic answers with sources."
        )

    def set_ai_endpoint(self, endpoint: AIEndpointConfig) -> None:
        self.set_ai_config(self.ai_enabled, endpoint.normalized_provider, endpoint.model,
                           endpoint.base_url or "")
        self.ai_timeout = float(endpoint.timeout or 30.0)
        self.config.ai_timeout = self.ai_timeout
        self._persist_config(emit=True)

    def test_ai_connection(self, provider: str, model: str, base_url: str = "") -> None:
        prov = normalize_ai_provider(provider)
        url = (base_url or self._ai_base_url(prov)).rstrip("/")

        def work():
            if prov == "ollama":
                adapter = OllamaAdapter(url, model, timeout=4.0)
            else:
                adapter = LMStudioAdapter(url, model, timeout=4.0)
            return adapter.test_connection(timeout=4.0)

        self._run(lambda: work(), lambda result: self.aiTestResult.emit(bool(result[0]), str(result[1])),
                  lambda message: self.aiTestResult.emit(False, message))

    def list_ai_models(self, provider: str, callback, base_url: str = "") -> None:
        prov = normalize_ai_provider(provider)
        url = (base_url or self._ai_base_url(prov)).rstrip("/")

        def work():
            if prov == "ollama":
                adapter = OllamaAdapter(url, "", timeout=4.0)
            else:
                adapter = LMStudioAdapter(url, "", timeout=4.0)
            return adapter.list_models(timeout=4.0)

        def done(models):
            try:
                callback(list(models))
            except Exception:
                pass

        def fail(message):
            try:
                callback([], message)
            except Exception:
                pass

        self._run(work, done, fail)

    # ---- shared timeline cursor --------------------------------------
    def set_cursor_index(self, index: int, *, keep_selection: bool = False) -> None:
        index = self.cursor.set_index(index)
        self.playing = False
        self._play_timer.stop()
        self.playingChanged.emit(False)
        if not keep_selection:
            self.selection = None
            self.selectionChanged.emit()
        self.cursorChanged.emit()

    def set_cursor_frame(self, frame_id: str, *, keep_selection: bool = True) -> None:
        idx = self.pack.frame_index(frame_id)
        if idx >= 0:
            self.set_cursor_index(idx, keep_selection=keep_selection)

    def step_cursor(self, delta: int, *, include_missing: bool = False) -> None:
        if include_missing:
            self.cursor.all_indices_step(delta)
        else:
            self.cursor.step(delta, land_on_present=True)
        self.playing = False
        self._play_timer.stop()
        self.playingChanged.emit(False)
        self.selection = None
        self.selectionChanged.emit()
        self.cursorChanged.emit()

    def _advance_playback(self) -> None:
        present = self.cursor.present_indices()
        if not present:
            self.set_playing(False)
            return
        cur = self.cursor.index
        nxt = next((i for i in present if i > cur), present[0])
        self.cursor.set_index(nxt)
        self.selection = None
        self.selectionChanged.emit()
        self.cursorChanged.emit()

    def set_playing(self, playing: bool) -> None:
        playing = bool(playing) and bool(self.cursor.present_indices())
        if playing and self.reduce_motion:
            self.statusMessage.emit("Automatic playback is off because reduced motion is enabled. Use step controls.")
            self.playing = False
            self._play_timer.stop()
            self.playingChanged.emit(False)
            return
        if playing == self.playing and self._play_timer.isActive() == playing:
            return
        self.playing = playing
        if playing:
            if self.cursor.current() is None or self.cursor.current().missing:
                self.cursor.set_index(self.pack.initial_index())
            self._play_timer.start()
        else:
            self._play_timer.stop()
        self.playingChanged.emit(playing)

    def toggle_play(self) -> None:
        self.set_playing(not self.playing)

    def frame_volume(self, index: int | None = None) -> DerivedVolume | None:
        return self.pack.frame(self.cursor.index if index is None else index)

    # ---- radar selection / slice -------------------------------------
    def set_selection(self, lat: float, lon: float, z_km: float) -> None:
        cur = self.cursor.current()
        if cur is None or cur.missing:
            self.selection = None
            self.selectionChanged.emit()
            return
        self.selection = {
            "lat": float(lat), "lon": float(lon), "z_km": float(z_km),
            "frame_id": cur.frame_id, "quality": "", "dbz": None,
        }
        self.selectionChanged.emit()

    def clear_selection(self) -> None:
        self.selection = None
        self.selectionChanged.emit()

    def focus_period(self, key: str, *, highlight: bool = False) -> None:
        """Select one forecast period in Today; used by citations."""
        self.selected_period_key = key or ""
        if highlight and key:
            self.highlight_period_keys.add(key)
        self.periodFocusChanged.emit(self.selected_period_key)

    def set_slice_fraction(self, fraction: float) -> None:
        fraction = max(0.0, min(1.0, float(fraction)))
        if abs(fraction - self.slice_fraction) < 1e-6:
            return
        self.slice_fraction = fraction
        self.sliceChanged.emit()

    def set_workspace(self, name: str) -> None:
        if name not in WORKSPACES or name == self.workspace:
            return
        self.workspace = name
        self.workspaceChanged.emit(name)

    def set_presentation(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.presentation:
            return
        self.presentation = enabled
        self.presentationChanged.emit(enabled)

    # ---- Radar Room / Storm Lab shared state -----------------------------
    def set_radar_product(self, product) -> None:
        prod = RadarProduct.from_value(product)
        self.radar_product = prod
        self.config.radar_product = prod.value
        try:
            self._persist_config(emit=False)
        except Exception:
            pass
        self.settingsChanged.emit()

    def set_rhi_transect(self, transect: RhiTransect | None) -> None:
        if transect is not None and not isinstance(transect, RhiTransect):
            try:
                transect = RhiTransect(**transect)
            except Exception:
                return
        self.rhi_transect = transect
        if transect is None:
            self.rhi_slice = None
            self.rhiSliceChanged.emit(None)
        self.rhiTransectChanged.emit(transect)

    def set_rhi_slice(self, slice_data: RhiSlice | None) -> None:
        self.rhi_slice = slice_data
        self.rhiSliceChanged.emit(slice_data)

    def set_split_pane(self, enabled: bool = False, left: str = "REF", right: str = "SRV", preset: str = "") -> None:
        self.split_pane.enabled = bool(enabled)
        self.split_pane.left_product = str(left or "REF")
        self.split_pane.right_product = str(right or "SRV")
        self.split_pane.preset = str(preset or "")
        self.config.split_pane_enabled = self.split_pane.enabled
        self.config.split_left_product = self.split_pane.left_product
        self.config.split_right_product = self.split_pane.right_product
        try:
            self._persist_config(emit=False)
        except Exception:
            pass
        self.splitPaneChanged.emit()

    def set_chunk_state(self, state: ChunkAssemblyState) -> None:
        self.chunk_state = state
        self.chunkStateChanged.emit()

    def set_ambient(self, ambient: AmbientLayerState) -> None:
        self.ambient = ambient
        self.ambientChanged.emit()

    def radar_feed_status(self) -> dict:
        """Feed health for AI tools; never claims live data when offline/replay."""
        volume = getattr(self, "live_volume", None)
        state = "fresh"
        scan_time = None
        station = ""
        if self.app_mode != AppMode.LIVE or self.offline:
            state = "offline"
        elif volume is None:
            state = "unavailable"
        else:
            vol = getattr(volume, "volume", volume)
            scan_time = getattr(volume, "scan_time", None) or getattr(getattr(vol, "scan", None), "scan_time", None)
            station = getattr(volume, "station_id", "") or getattr(getattr(vol, "scan", None), "station", "")
            if scan_time is not None:
                age_s = max(0.0, (utcnow() - scan_time).total_seconds())
                if age_s > 900:
                    state = "stale"
            else:
                state = "stale"
        return {
            "state": state,
            "available": state in {"fresh", "stale"},
            "stale": state == "stale",
            "offline": self.offline or self.app_mode != AppMode.LIVE,
            "station": station,
            "scan_time": scan_time.isoformat() if scan_time else None,
            "detail": self.live_volume_status or "Live radar has not been fetched.",
            "source": "NOAA NEXRAD Level II",
        }

    def set_setting(self, key: str, value) -> None:
        if key == "reduce_motion":
            self.reduce_motion = bool(value)
            if self.reduce_motion:
                self.set_playing(False)
        elif key == "accessible_palette":
            self.accessible_palette = bool(value)
        if hasattr(self.config, key):
            try:
                setattr(self.config, key, value)
                self._persist_config(emit=False)
            except Exception:
                pass
        self.cache.set_setting(key, value)
        self.settingsChanged.emit()

    # ---- descriptions used in the header -----------------------------
    def mode_label(self) -> str:
        if self.snapshot is None:
            if self.weather_loading:
                return "LOADING"
            if self.app_mode == AppMode.REPLAY:
                return "REPLAY MODE"
            return "NO DATA"
        if self.weather_error:
            return "ERROR"
        if self.snapshot.mode == "sample":
            return "SAMPLE DATA"
        if self.app_mode == AppMode.REPLAY:
            return "REPLAY MODE"
        if self.snapshot.mode == "cached" or self.offline:
            return "CACHED"
        return "LIVE"

    def provenance_line(self) -> str:
        cur = self.cursor.current()
        stamp = cur.label if cur else "—"
        if self.snapshot is not None:
            age = self.snapshot.forecast_status.detail
            if self.snapshot.forecast_status.fetched_at is not None:
                age = f"forecast {format_age(self.snapshot.forecast_status.fetched_at)}"
            else:
                age = self.snapshot.forecast_status.state
            return f"MIST · {self.mode_label()} · {self.snapshot.location.label} · {age} · replay frame {stamp}"
        return f"MIST · {self.mode_label()} · replay frame {stamp}"
