# MIST architecture

MIST is a native Qt/PySide6 desktop application with strict separation between data contracts, providers, analysis, rendering, AI and UI.

## Process and threading model

One Qt GUI process. No server, no daemon, no web view.

- **UI thread:** Qt widgets, painting (OpenGL + QPainter overlay), state signals. Network I/O, archive decoding, pack loading, tile fetching and model calls run off this thread.
- **Background workers:** `state._Worker` is a `QRunnable` run on `QThreadPool`. Worker `done`/`error` signals are bridged through queued `AppState` signals, so callbacks always run on the main/GUI thread. Pending callback bridges are kept alive until delivery. AI adapters, live tile fetch, Storm Lab live volume loading and location search also use background runnables with their own request-generation checks.
- **Request tokens:** each asynchronous request carries a monotonically increasing token (`_weather_token`, `_alerts_token`, `_radar_token`, `_ai_token`, plus UI request generations). Changing location, mode or question invalidates earlier work, so old-location data, stale tile/volume results or old AI chunks cannot land late.
- **Decoding caches:** `StormPack` keeps a bounded LRU of decoded volumes with byte accounting (6 in the app). Live NEXRAD keeps at most three recent volumes per station on disk and rejects stale station/source results. Tile caches are bounded (500 files / 32 MB per cache) and pruned periodically.
- **AI cancellation:** adapters stream responses and check a cancel event; **Cancel** aborts/closes the active HTTP stream, increments `_ai_token`, drops late chunks and returns the deterministic answer with a stop note.

## Shared contracts (`mist_weather/contracts.py`)

Defined once and consumed by every workspace:

| Contract | Purpose |
| --- | --- |
| `WeatherSnapshot` | Station/place, current observation, hourly and daily periods, forecast/observation freshness, provenance, mode (`live`, `cached`, `sample`), sample flag, alerts reference and optional `SupplementalMetrics`. |
| `OfficialAlert` / `AlertFeed` | Stable alert ID, event/headline, issuing authority, area, issue/expiration/onset times, status, instructions, optional geometry, source URL, mode, fetch time, and feed state (`fresh`, `stale`, `unavailable`, `sample_not_checked`, etc.). |
| `RadarScan` / `RadarSweep` | Station, site elevation, scan time, volume ID, product, sweep angles, gate geometry, source IDs, provenance and VCP/live flag. |
| `DerivedVolume` | Gridded dBZ array `[z, y, x]` with NaN missing, `quality` mask (`QUALITY_NONE=0`, `QUALITY_GATE=1`, `QUALITY_GRIDDED=2`), per-voxel gate metadata, composite + quality, bounds and constants. |
| `VolumeSample` | Inspector result: value, quality classification/label, lat/lon/height, gate metadata, derivation text, contributing scan, `in_grid`. |
| `DataProvenance` | Stable ID, source, product, place, units, valid/acquisition time, fetch time, mode, URL, notes. |
| `TimelineCursor` | Ordered frame refs (including explicit missing refs), current index, present/missing helpers, stepping with or without gaps, playback interval. Shared by Radar Room, Storm Lab, the timeline dock and AI gap tools. |
| `AppMode` / `SavedLocation` / `RadarSite` | Top-level LIVE vs REPLAY mode; persisted saved cities with home/pin/order flags, zip, nearest radar sites and timezone. |
| `SupplementalMetrics` | Open-Meteo enrichment: US AQI, PM2.5, ozone, UV index, sunrise/sunset/daylight, 24 h / 48 h precipitation, stale/detail/source. |
| `DryWindowPreset` | Outdoor window limits: max rain chance, optional max wind/gust, min/max temperature, minimum duration. Four built-in presets plus Custom. |
| `LiveRadarTileFrame` / `LiveVolumeScan` | Live tile frame metadata (source, timestamp, URL template, forecast flag, attribution) and live decoded NEXRAD volume metadata (station, VCP, sweeps, scan time, source key). |
| `AIStreamChunk` / `AIEndpointConfig` / `AppConfig` | Streaming token events; provider/base URL/model/timeout; persisted config v2 with saved locations, units, polling intervals, tray/notifications, presets, AI and window geometry. |
| Answer / citation objects (`ai/base.py`, `ai/desk.py`) | Answer text/headline, source (`deterministic`, `deterministic_fallback`, model provider), validation status, highlight period keys, citations with typed actions (`select_period`, `select_scan`, `show_periods`, `open_url`, etc.). |

Conventions:

- **Units:** canonical storage in °F, mph, inHg, miles, inches, °, km; radar reflectivity is **dBZ**. UI converts for display according to Settings (temperature, wind, pressure, distance, precipitation).
- **Time:** timezone-aware UTC datetimes everywhere in the core; localized only for display using the place's IANA timezone. Sample fixture dates are generated relative to the current date so the demo remains in the afternoon/next-afternoon window.
- **Missing masks:** `None`/NaN/quality 0 are preserved end to end. Zero is a real value only when supplied as zero.
- **Stable IDs:** NWS URLs / `test-hourly:<start>` for forecast periods; alert IDs from NWS; `KTLX-YYYYMMDD-HHMMSS` for offline scan frames; `live-<station>-<timestamp>` for live volumes; pack file hashes in `SHA256SUMS.json`.
- **Modes:** `live`, `cached`, `sample`, `replay`, `unavailable` are explicit on each record and labeled in the UI. Historical replay data never masquerades as current alerts or live observations. `AppMode.LIVE` is the default; sample places force `AppMode.REPLAY`.

## Modules

### Configuration and providers (`mist_weather/config.py`, `mist_weather/providers/`)

- `config.py` — `config.json` v2 under `~/.config/mist-weather/` (`XDG_CONFIG_HOME` / `MIST_CONFIG_PATH` override). First run seeds one real saved home location (Denver, CO) and LIVE mode. Atomic writes use a unique temp file + `os.replace`; corrupt/truncated config is backed up and rebuilt; field coercion ignores bad values and parses string booleans safely.
- `places.py` — built-in live places (Denver, Seattle, Miami, New York, Moore), the fictional `sample-cedar-valley`, a WSR-88D site table with `nearest_radar_sites()`, and keyless geocoding: Open-Meteo geocoding for names, Zippopotam.us for US ZIP codes, Nominatim fallback, cached results and bounded retries. Sample places cannot be saved as real home locations.
- `nws.py` — NWS API client: `/points`, hourly/daily forecast, nearest-station latest observation, active alerts; connect/read timeouts, bounded retries with backoff/`Retry-After` cap, User-Agent, partial-feed handling, normalization to contracts, provenance and source IDs. When NWS gridpoints fail it can fall back to Open-Meteo forecast data while keeping NWS alerts separate. It also merges Open-Meteo enrichment and records extra provenance.
- `open_meteo.py` — keyless Open-Meteo provider: `fetch_supplemental()` for AQI, PM2.5, ozone, UV, sunrise/sunset/daylight and precipitation totals; `fetch_weather()` as a non-US / NWS-failure forecast fallback with explicit unavailable alerts. Failure is explicit and never sample data.
- `cache.py` — `MistCache`: thread-safe SQLite store (one connection per operation, closed reliably) with settings, cache metadata, disk HTTP cache bodies, ETag/304 support, stale fallback, corrupt-database backup/rebuild, bounded HTTP cache (256 entries / 64 MB default) and pruning. `cache_dir()` resolves per-home cache storage; `MIST_CACHE_DIR` overrides the default `~/.cache/mist-weather`.
- `fixtures.py` — fictional Cedar Valley forecast/observation fixture; dates anchored to the current local day for the signature demo, including a deliberate missing 4 PM PoP. Used only in explicit REPLAY/sample mode.

### Analysis (`mist_weather/analysis/`)

- `dry_window.py` — deterministic afternoon window ranking. Algorithm:
  1. Select the target afternoon (12:00–18:00 local, hours 12–17). If the current local time is after 18:00, use the next local day and say the current afternoon has passed. During the afternoon, candidate windows must start at or after the current local hour.
  2. Group hourly periods by local hour. Missing hours are not zero. Windows are contiguous blocks of the preset duration (1 or 2 hours, default 2) where both periods exist and have a rain-chance value.
  3. When a preset is active, evaluate it against preset limits (rain chance, wind/gust, temperature); missing wind/temperature rejects the window honestly. Rank eligible candidates by lowest **maximum** hourly PoP, then lowest **mean**, then earliest local start.
  4. Emit all candidates, omitted hours/windows with reasons, used period keys, caveat (“lowest forecast rain chance, not a guarantee of dry conditions”), next-afternoon note when relevant, sample-data note, preset name/limits and source URL. It never combines hourly percentages into a multi-hour probability.
- `alerts.py` — alert lifecycle normalization: active, updated, cancelled, replaced, expired, no-alert-returned, feed-unavailable, alert without geometry. Archived/historical alerts are never counted as current. Lifecycle diffing detects new, updated, upgraded (e.g. Severe Thunderstorm Warning → Tornado Warning), cancelled and expired alerts for notifications.
- `snapshot.py` — builds compact, validated structured snapshots for AI and citation validation.

### Radar (`mist_weather/radar/`, `tools/build_storm_pack.py`)

- `pack.py` — `StormPack` reads manifest and SHA256SUMS, exposes frames, cursor factory, bounded LRU frame loading, `sample_volume()` and `sample_composite()`. Sampling returns measured/estimated/outside quality, gate metadata and derivation. `grid_latlon()` maps grid indices to lat/lon.
- `live_tiles.py` — keyless live 2D radar: RainViewer index parsing for past + nowcast frames with IEM single-frame fallback; tile and basemap (Esri World Dark Gray / OSM fallback) fetching with disk cache and pruning; Web Mercator helpers; haversine/bearing; alert geometry polygon/point helpers and category colors. No network on import or widget construction.
- `live_nexrad.py` — live NOAA NEXRAD Level II: S3 XML listing with yesterday rollover and safe DTD/entity rejection; latest V06 object lookup; download with 3-recent-volume disk bound; pure-Python Archive II/bzip2/gzip/message splitting and Message 31/1 reflectivity decoding into `DerivedVolume`/`LiveVolumeScan`, malformed-radial guards, VCP/sweep metadata and next-nearest-site helper.
- `colormap.py` — fixed dBZ → RGBA map used by 2D and 3D views. Missing data is transparent.
- `tools/build_storm_pack.py` — reproducible historical pack builder (MetPy only at build time). See `DATA_SOURCES.md`.
- Offline pack lives in `mist_weather/data/storm_pack/`.

### Renderers (`mist_weather/render/`)

- `gl_volume.py` — `VolumeRenderWidget(QOpenGLWidget)`: OpenGL 3.3 ray-marched 3D texture volume over a grid box, lit 2D slice plane, orbit/overhead/side camera, altitude/pitch, threshold/elevation-lock controls, draggable slice, click picking, compass, dBZ legend, mode/cinematic labels, and a `paintGL` QPainter overlay. Emits `rendererFailed` on context/shader failure so UI can fall back. Records adapter/version and paint timings for profiling. Data View is the default; Cinematic adds lighting and illustrative cloud sprites, always labelled “illustrative — not measured”. Programs, VAOs and textures are released with a current context on frame swap, station change and teardown.
- `fallback.py` — `FallbackSliceWidget(QWidget)`: pure `QPainter` vertical slice of the same `slice_rgba` and quality data, with altitude/longitude axes, dBZ legend, slice dragging and click-to-inspect. Row 0 is the lowest height, flipped for screen Y-down rendering. No OpenGL, no GPU, no AI.
- `__init__.py` — exports the renderers and GL availability flag.

### AI (`mist_weather/ai/`, `mist_weather/ui/ai_pane.py`)

- `base.py` — `AIAdapter` abstraction, `validate_loopback_url()` (literal loopback only) and `validate_endpoint_url()` (loopback, private LAN/link-local/RFC1918, Tailscale `100.64.0.0/10` or `*.ts.net`, mDNS `*.local`; rejects public hosts, lookalikes, credentials, queries/fragments and non-http(s) schemes), cancellation, stream chunk types and `make_adapter()` for Ollama plus OpenAI-compatible providers (LM Studio, llama-server, vLLM, OpenAI-compatible).
- `ollama.py` — Ollama `/api/tags`, chat streaming and connection test with strict NDJSON parsing, partial UTF-8/line handling, cancellation and response closing.
- `lmstudio.py` — OpenAI-compatible `/models` and `/chat/completions` streaming and connection test with strict SSE parsing (multi-line data, keepalives, incomplete/malformed stream rejection), cancellation and response closing.
- `tools.py` — typed read-only tools over snapshot/supplemental/saved-city summaries/live radar/pack: forecast periods, dry-window calculation, preset solver, gap explanation, scan selection inspection, official alerts, current conditions, daily forecast, supplemental metrics, saved-city comparison and live radar summary. Arguments are schema-validated and unknown args rejected; no shell, browsing, private files or writes.
- `desk.py` — orchestrates the question: official-warning intent bypasses AI; a deterministic answer is always computed; if AI is enabled and reachable, the model request uses a compact bounded snapshot/tools and can stream tokens (`answer_stream`). The result is validated; any invented number, invalid citation, wrong place/time, dropped disclosure, malformed stream, timeout or failure falls back to the deterministic answer with citations. Citation actions target period keys, scan IDs or source URLs. New deterministic intents cover morning brief, storm threat check and saved-city comparison.
- `ui/ai_pane.py` — collapsible desk with quick-action chips, quick questions, model bar/settings, streaming preview card, cancellation, safe markdown-to-rich-text escape/render (no raw HTML/external images), answer cards, citation actions and stale-chunk filtering.

### UI (`mist_weather/ui/`)

- `app.py` — QApplication bootstrap, platform selection (XWayland/xcb on Wayland with DISPLAY), theme, icon, `--home`/`--replay`/`--location`/`--minimized`/`--smoke` startup, smoke cleanup.
- `main_window.py` — shell: top bar (brand, workspace tabs, location selector, Offline, AI Desk, Settings, Present, Refresh), stacked workspaces, collapsible AI pane, shared timeline dock (transport controls, cursor, missing-slot label), presentation bar with mode and sources, status bar, shortcuts, `SettingsDialog`, `LocationDialog` (async search with generation filtering), tray menu/notifications, and polling timers (alerts/radar/forecast).
- `today.py` — Today workspace: sample/replay banners, setup and unavailable states, current conditions, wind compass, pressure trend, environment/supplemental card, 48-hour charts, dry-window preset controls/results with source links, official alerts with lifecycle states, next rain/wind shift, highlighted hourly rows, daily outlook, freshness footer. Honours unit preferences.
- `radar_room.py` — Radar Room: live/replay layers, tile image cache and background fetching with stale-frame protection, vector basemap fallback, reflectivity compositing, shared cursor, blank missing-frame overlay, pan/zoom/place pin, inspect, opacity, compare split, alert geometry layer/click inspection, radar-site pins, legend and attribution.
- `storm_lab.py` — Storm Lab: live NEXRAD station selector/refresh/banner and historical source selector, view controls, camera/pitch, slice axis/slider, threshold, elevation lock, renderer fallback, GL/fallback stack, controller, inspector; stale live results are discarded and timers/workers stop on close.
- `widgets.py` — `TimelineBar` (shared cursor, missing slot label), `Pill`, `BrandMark`, `Card`, `CompassWidget`, `WindBarChartWidget`, `SunProgressBar`, charts, `logo_pixmap`.
- `theme.py` — ink navy, graphite, white text, thin amber accent; optional reduced motion and accessible palette settings.

### State (`mist_weather/state.py`)

`AppState` is the single QObject shared by every workspace. It owns the cache, provider, Open-Meteo provider, storm pack, shared cursor, saved locations, config, live radar frames/volume, supplemental metrics, current snapshot/alerts, workspace, selection/slice, playback timer, offline setting, AI configuration and conversation answer. Signals include: `snapshotChanged`, `supplementalChanged`, `alertsChanged`, `cursorChanged`, `selectionChanged`, `sliceChanged`, `weatherBusy`, `aiBusy`, `aiAnswer`, `aiError`, `aiTestResult`, `aiStreamChunk`, `offlineChanged`, `playingChanged`, `workspaceChanged`, `presentationChanged`, `aiConfigChanged`, `periodFocusChanged`, `statusMessage`, `settingsChanged`, `locationsChanged`, `configChanged`, `appModeChanged`, `liveRadarChanged`, `liveVolumeChanged`, `pollingStatus`, `alertNotification`.

Key rules enforced in state:

- `load_place()` immediately clears snapshot, alerts, highlights, selection, storm volume, live radar and AI conversation, increments tokens, and marks loading. Foreground never shows old-place or sample data for a new live place. A sample place forces REPLAY.
- Saved-location CRUD, search and mode switching persist config and emit location/mode signals; location search and AI callbacks are delivered on the main thread.
- Offline mode uses only cached weather; absence produces explicit unavailable states, not sample fallback.
- `set_cursor_index()` clears the displayed volume and inspector when the cursor lands on a missing slot; the timeline shows the explicit gap.
- `refresh_alerts()` emits `alertNotification` only for fresh LIVE alerts that pass notification policy; `refresh_radar()` fetches live tile frames and the nearest-site live volume off-thread with stale-token/place checks.
- AI questions carry snapshot, supplemental metrics, saved-city snapshots, radar summary, mode and active preset; stream chunks are filtered by `_ai_token`, including after cancel. Citations are applied by the main window to move workspace, cursor, period or URL.

## Data flow

```
NWS API ─────────► NWSProvider ──► WeatherBundle (snapshot + AlertFeed)
Open-Meteo API ──► OpenMeteoProvider ──► enrichment / forecast fallback
geocoding APIs ──► places.geocode ──► SavedLocation + nearest WSR-88D sites
                                  │ SQLite/HTTP cache
                                  ▼
                      AppState ──► Today / Radar Room / AI pane
                          │
KTLX pack ──► StormPack ──┼──► TimelineCursor ──► Radar Room / Storm Lab / TimelineBar
NOAA S3 ────► Live NEXRAD decoder ──┤
RainViewer/IEM ──► live radar tiles ─┤
                          └──► AI tools / deterministic analysis ──► AnswerCard citations
```

## Storage layout

- `~/.config/mist-weather/config.json` (`XDG_CONFIG_HOME`, `MIST_CONFIG_PATH` overrides): settings, saved locations, presets, AI config, window geometry.
- `~/.local/share/mist-weather/` (`MIST_HOME` overrides): `mist.db` (SQLite settings/cache metadata), `cache/` (HTTP bodies, live tile and basemap caches, live NEXRAD volumes), plus `app/`, `venv/`, `bin/` for the user-level install. `MIST_CACHE_DIR` overrides the cache root; default fallback is `~/.cache/mist-weather`.
- Storm pack stays read-only inside the installed package copy.

No data is shared with other applications or projects. MIST's installer writes only its own files, menu entry, icon, Desktop shortcut and `~/.local/bin/mist-weather`.

## Testing architecture

The offscreen suite has **211 passing tests and 2 opt-in skips** (real Ollama, real OpenGL):

- `tests/test_providers.py` (50) — NWS parsing, freshness, caching, partial/outage, timezones and DST, Open-Meteo enrichment/fallback, geocoding/retries, config atomic/corrupt/boolean handling, cache corruption/eviction, state location CRUD/mode/live boot/alert notifications/stale-result cancellation.
- `tests/test_alerts.py` (18) — alert lifecycle and feed states, no-geometry alerts, replay never current, upgrade detection.
- `tests/test_dry_window.py` (14) — ranking, gaps, ties, afternoon rollover, no-PoP-not-zero, custom presets and honest rejections.
- `tests/test_radar_pack.py` (15) — checksums, pinned sources, scan times, masks, missing slot, sampling, bounded cache, independent reference tolerance, live decoder parsing/XML safety.
- `tests/test_radar_room.py` (14) — replay/live layers, tile cache bounds, Web Mercator/alert geometry, playback/timer cleanup, stale tile guards, projection/hit tests.
- `tests/test_render.py` (12) — colormap, fallback, slice geometry, malformed radial safeguards, GL resource cleanup, opt-in real GL context check.
- `tests/test_ai_trust.py` (50) — dry-window answers, citations, invented numbers/citations fallback, wrong place/time, timeouts, loopback/private/LAN/Tailscale endpoint checks, streaming/cancel, malformed streams, schema validation, prompt bounds, markdown safety, UI settings/quick actions; opt-in real Ollama test.
- `tests/test_today_ui.py` (19) and `tests/test_state_ui.py` (18) — Today charts/cards/presets/units, shell/settings/locations/tray/polling, worker main-thread delivery, dry-window highlights/citations, place-switch clearing, gap citation jump, measured-value inspector, missing-slot clearing, forced fallback, presentation view.
- `tools/profile_storm.py` — repeatable frame timing/profile capture.
- `tools/capture_screenshots.py` — real window captures and citation-jump assertion; uses a temporary `MIST_HOME` so user data is untouched.
