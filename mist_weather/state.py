"""Application state, background workers and the one shared timeline cursor."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal

from .ai.base import DeskAnswer, DeskRequest
from .ai.desk import WeatherDesk
from .ai.lmstudio import LMStudioAdapter
from .ai.ollama import OllamaAdapter
from .contracts import AlertFeed, DerivedVolume, Place, TimelineCursor, WeatherSnapshot
from .providers.cache import MistCache
from .providers.nws import NWSProvider, WeatherBundle
from .providers.places import ALL_PLACES, list_places
from .radar.pack import StormPack
from .util import iso_utc, utcnow

WORKSPACES = ("today", "radar", "storm")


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
            self.signals.error.emit(str(exc))
        else:
            self.signals.done.emit(result)


class AppState(QObject):
    """UI-independent state for the main window and all four workspaces."""

    snapshotChanged = Signal()
    alertsChanged = Signal()
    cursorChanged = Signal()
    selectionChanged = Signal()
    sliceChanged = Signal()
    weatherBusy = Signal(bool, str)
    aiBusy = Signal(bool)
    aiAnswer = Signal(object)
    aiError = Signal(str)
    aiTestResult = Signal(bool, str)
    offlineChanged = Signal(bool)
    playingChanged = Signal(bool)
    workspaceChanged = Signal(str)
    presentationChanged = Signal(bool)
    aiConfigChanged = Signal()
    periodFocusChanged = Signal(str)
    statusMessage = Signal(str)
    settingsChanged = Signal()

    PLAY_INTERVAL_MS = 750

    def __init__(self, *, home: str | Path | None = None, offline: bool | None = None,
                 place_id: str | None = None, parent=None):
        super().__init__(parent)
        self.cache = MistCache(home=home)
        self.places: list[Place] = list_places(self.cache)
        if offline is None:
            env_off = os.environ.get("MIST_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
            saved = self.cache.get_setting("offline", False)
            offline = bool(env_off or saved)
        self.offline = bool(offline)
        self.provider = NWSProvider(self.cache, offline=self.offline)
        self.pack = StormPack(max_cached=6)
        self.cursor: TimelineCursor = self.pack.make_cursor()
        self.place: Place = self._initial_place(place_id)
        self.snapshot: WeatherSnapshot | None = None
        self.alerts: AlertFeed | None = None
        self.weather_loading = False
        self.weather_error = ""
        self._weather_token = 0
        self._ai_token = 0
        self._workers: set[_Worker] = set()
        self._desk: WeatherDesk | None = None

        self.ai_enabled = bool(self.cache.get_setting("ai_enabled", False))
        self.ai_provider = str(self.cache.get_setting("ai_provider", "ollama") or "ollama")
        self.ai_model = str(self.cache.get_setting("ai_model", "") or "")
        self.ai_timeout = 30.0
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
        self._warm_pack()

    # ---- setup helpers ------------------------------------------------
    def _initial_place(self, place_id: str | None) -> Place:
        wanted = place_id or os.environ.get("MIST_PLACE") or self.cache.get_setting("last_place_id", "denver-co")
        for p in self.places:
            if p.id == wanted:
                return p
        return self.places[0]

    def _run(self, fn, on_done, on_error=None) -> None:
        worker = _Worker(fn)
        self._workers.add(worker)

        def finish(result):
            self._workers.discard(worker)
            on_done(result)

        def fail(message):
            self._workers.discard(worker)
            if on_error is not None:
                on_error(message)
            else:
                self.statusMessage.emit(f"Background task failed: {message}")

        worker.signals.done.connect(finish)
        worker.signals.error.connect(fail)
        QThreadPool.globalInstance().start(worker)

    def _warm_pack(self) -> None:
        def work():
            for ref in self.pack.frames:
                if not ref.missing:
                    self.pack.load_frame(ref.frame_id)
            return True
        self._run(work, lambda _res: None, lambda _msg: None)

    # ---- weather loading ---------------------------------------------
    def start(self) -> None:
        self.load_place(self.place)

    def load_place(self, place: Place) -> None:
        """Load one location. Previous location data is cleared before loading."""
        self._weather_token += 1
        token = self._weather_token
        self.place = place
        self.snapshot = None
        self.alerts = None
        self.weather_error = ""
        self.weather_loading = True
        self.last_answer = None
        self.highlight_period_keys = set()
        self.selected_period_key = ""
        self.cache.set_setting("last_place_id", place.id)
        self.snapshotChanged.emit()
        self.alertsChanged.emit()
        self.weatherBusy.emit(True, f"Loading {place.label}…")

        offline = self.offline
        self._run(
            lambda: self.provider.fetch_weather(place, offline=offline),
            lambda bundle: self._weather_done(token, place, bundle),
            lambda message: self._weather_failed(token, place, message),
        )

    def _weather_done(self, token: int, place: Place, bundle: WeatherBundle) -> None:
        if token != self._weather_token or place.id != self.place.id:
            return
        self.snapshot = bundle.snapshot
        self.alerts = bundle.alerts
        self.weather_loading = False
        self.weather_error = ""
        self.weatherBusy.emit(False, "")
        self.snapshotChanged.emit()
        self.alertsChanged.emit()
        if bundle.snapshot.mode == "sample":
            self.statusMessage.emit("Sample data loaded — not live weather.")
        else:
            self.statusMessage.emit(f"{place.label} loaded.")

    def _weather_failed(self, token: int, place: Place, message: str) -> None:
        if token != self._weather_token or place.id != self.place.id:
            return
        self.snapshot = None
        self.alerts = None
        self.weather_loading = False
        self.weather_error = message
        self.weatherBusy.emit(False, "")
        self.snapshotChanged.emit()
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
        self.cache.set_setting("offline", offline)
        self.offlineChanged.emit(offline)
        self.statusMessage.emit("Offline mode on — cached weather and the offline storm pack only." if offline
                                else "Online mode on — refreshing weather feeds.")
        # Reload so feed state and age are honest for the new mode.
        self.load_place(self.place)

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
        known = [p.label for p in self.places]
        provider = self.ai_provider if self.ai_enabled else "none"
        model = self.ai_model if self.ai_enabled else ""
        now = utcnow()
        desk = WeatherDesk()
        self._desk = desk
        self.aiBusy.emit(True)

        request = DeskRequest(
            question=question, snapshot=snap, alerts=alerts, cursor=cursor, pack=pack,
            selection=selection, now=now, provider=provider, model=model,
            timeout=self.ai_timeout, known_places=known,
        )
        self._run(
            lambda: desk.answer(request),
            lambda answer: self._answer_done(token, answer),
            lambda message: self._answer_failed(token, message),
        )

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

    def set_ai_config(self, enabled: bool, provider: str, model: str) -> None:
        self.ai_enabled = bool(enabled)
        self.ai_provider = provider if provider in {"ollama", "lm_studio"} else "ollama"
        self.ai_model = (model or "").strip()
        self.cache.set_setting("ai_enabled", self.ai_enabled)
        self.cache.set_setting("ai_provider", self.ai_provider)
        self.cache.set_setting("ai_model", self.ai_model)
        self.aiConfigChanged.emit()
        self.statusMessage.emit(
            f"Local guide model on: {self.ai_provider} / {self.ai_model}" if self.ai_enabled
            else "Local guide model off — deterministic answers with sources."
        )

    def test_ai_connection(self, provider: str, model: str) -> None:
        def work():
            if provider == "lm_studio":
                adapter = LMStudioAdapter(os.environ.get("MIST_LMSTUDIO_URL", "http://127.0.0.1:1234/v1"), model, timeout=4.0)
            else:
                adapter = OllamaAdapter(os.environ.get("MIST_OLLAMA_URL", "http://127.0.0.1:11434"), model, timeout=4.0)
            return adapter.test_connection(timeout=4.0)

        self._run(lambda: work(), lambda result: self.aiTestResult.emit(bool(result[0]), str(result[1])),
                  lambda message: self.aiTestResult.emit(False, message))

    def list_ai_models(self, provider: str, callback) -> None:
        def work():
            if provider == "lm_studio":
                adapter = LMStudioAdapter(os.environ.get("MIST_LMSTUDIO_URL", "http://127.0.0.1:1234/v1"), "", timeout=4.0)
            else:
                adapter = OllamaAdapter(os.environ.get("MIST_OLLAMA_URL", "http://127.0.0.1:11434"), "", timeout=4.0)
            return adapter.list_models(timeout=4.0)

        def done(models):
            try:
                callback(list(models))
            except Exception:
                pass

        self._run(work, done, lambda message: callback([], message))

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

    def set_setting(self, key: str, value) -> None:
        if key == "reduce_motion":
            self.reduce_motion = bool(value)
            if self.reduce_motion:
                self.set_playing(False)
        elif key == "accessible_palette":
            self.accessible_palette = bool(value)
        self.cache.set_setting(key, value)
        self.settingsChanged.emit()

    # ---- descriptions used in the header -----------------------------
    def mode_label(self) -> str:
        if self.snapshot is None:
            return "LOADING" if self.weather_loading else "NO DATA"
        if self.weather_error:
            return "ERROR"
        if self.snapshot.mode == "sample":
            return "SAMPLE DATA"
        if self.snapshot.mode == "cached" or self.offline:
            return "CACHED"
        return "LIVE"

    def provenance_line(self) -> str:
        cur = self.cursor.current()
        stamp = cur.label if cur else "—"
        if self.snapshot is not None:
            age = self.snapshot.forecast_status.detail
            if self.snapshot.forecast_status.fetched_at is not None:
                from .util import format_age
                age = f"forecast {format_age(self.snapshot.forecast_status.fetched_at)}"
            else:
                age = self.snapshot.forecast_status.state
            return f"MIST · {self.mode_label()} · {self.snapshot.location.label} · {age} · replay frame {stamp}"
        return f"MIST · {self.mode_label()} · replay frame {stamp}"
