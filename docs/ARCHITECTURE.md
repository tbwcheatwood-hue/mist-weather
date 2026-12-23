# MIST architecture

MIST is a native Qt/PySide6 desktop application with strict separation between data contracts, providers, analysis, rendering, AI and UI.

## Process and threading model

One Qt GUI process. No server, no daemon, no web view.

- **UI thread:** Qt widgets, painting (OpenGL + QPainter overlay), state signals. Network I/O, archive decoding, pack loading, tile fetching and model calls run off this thread.
- **Background workers:** `state._Worker` is a `QRunnable` run on `QThreadPool`. Worker `done`/`error` signals are bridged through queued `AppState` signals, so callbacks always run on the main/GUI thread. Pending callback bridges are kept alive until delivery. AI adapters, live tile fetch, Storm Lab live volume loading and location search also use background runnables with their own request-generation checks.
- **Request tokens:** each asynchronous request carries a monotonically increasing token (`_weather_token`, `_alerts_token`, `_radar_token`, `_ai_token`, plus UI request generations). Changing location, mode or question invalidates earlier work, so old-location data, stale tile/volume results or old AI chunks cannot land late.
- **Decoding caches:** `StormPack` keeps a bounded LRU of decoded volumes with byte accounting (6 in the app). Live NEXRAD keeps at most three recent volumes per station on disk and rejects stale station/source results. Tile caches are bounded (500 files / 32 MB per cache) and pruned periodically.
- **Async cache and workers:** `providers/cache.py` runs a cancellable background worker pool with ETag/`If-Modified-Since` revalidation, per-source TTLs, 429/5xx backoff and bounded LRU disk eviction. Live S3 chunk assembly, MRMS/GOES-19/GRIB2 fetching, radar parsing, 3D voxelization and SPC/NWS polling all run off the UI thread with cancellation and timeouts.
- **MCP server (opt-in):** `ai/mcp_server.py` is disabled by default and started only by `mist-weather --mcp` / `--mcp-http` or `mcp_enabled` in config. It binds loopback only and exposes five read-only tools.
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
| `AIStreamChunk` / `AIEndpointConfig` / `AppConfig` | Streaming token events; provider/base URL/model/timeout; persisted config v2 with saved locations, units, polling intervals, tray/notifications, presets, AI, window geometry, radar product, split pane, dispatch and MCP settings. |
| `RadarProduct` / `RadarProductMeta` / `RADAR_PRODUCT_META` | Dual-pol and derived radar products (`REF`, `VEL`, `SRV`, `CC`, `ZDR`, `KDP`, `ET`, `VIL`, `HC`) with labels, units and value ranges. |
| `SweepMetadata` / `ChunkAssemblyState` | Elevation sweep metadata and live Unidata real-time chunk (`S`/`I`/`E`) assembly progress. |
| `MrmsLayerConfig` / `SatelliteLayerConfig` / `AmbientLayerState` | Optional MRMS S3 (reflectivity, rotation, MESH) and GOES-19 ABI/GLM layer settings and state. |
| `SplitPaneState` / `RhiTransect` / `RhiSlice` | Synchronized dual-pane bounds/products/crosshair, shared A→B RHI transect and computed vertical slice grids. |
| `CellImpactCone` / `WatchImpact` / `StormCellTrack` (extended) | 15/30/45/60-minute motion cones, watch-list ETA impacts, VIL, MESH, gate-to-gate shear, CC drop and lightning-jump metrics. |
| `WarningSeverityTag` / `SpcMesoDiscussion` / `SpcWatch` / `SpcLsr` / `SpcOutlookDay` | Storm-based warning tags (observed/radar indicated/possible, hail/wind thresholds, PDS, emergencies) and SPC severe overlay records. |
| `DispatchConfig` / `McpConfig` | Outbound desktop/webhook/`ntfy`/Hermes dispatch (off until configured) and opt-in local read-only MCP server settings. |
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
- `cache.py` — `MistCache`: thread-safe SQLite store (one connection per operation, closed reliably) with settings, cache metadata, disk HTTP cache bodies, ETag/`If-Modified-Since` support, stale fallback, corrupt-database backup/rebuild, bounded LRU HTTP cache eviction and pruning, plus a cancellable background worker pool with per-source TTLs and 429/5xx backoff. `cache_dir()` resolves per-home cache storage; `MIST_CACHE_DIR` overrides the default `~/.cache/mist-weather`.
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
- `live_tiles.py` — keyless live 2D radar backed by Iowa Environmental Mesonet (IEM): TMS tiles (`ridge::USCOMP-N0Q-...`, single-site `ridge::{SITE}-N0B-...`) and WMS-T loops (`n0q-t.cgi`, `ridge.cgi`, `eet.cgi`) for CONUS composites; optional unsigned `s3://noaa-mrms-pds/` ingestion for 2-minute Composite Reflectivity, Azimuthal Shear/Rotation Tracks and MESH grids (degrades cleanly without GRIB2 decoding libraries); basemap (Esri World Dark Gray / OSM fallback) fetching with disk cache and pruning; Web Mercator helpers; haversine/bearing; alert geometry polygon/point helpers and category colors. No network on import or widget construction.
- `live_nexrad.py` — live NOAA NEXRAD Level II from unsigned/anonymous `s3://unidata-nexrad-level2/` for completed archive volumes and `s3://unidata-nexrad-level2-chunks/` for real-time chunks (`S` start/header, `I` intermediate sweeps, `E` end) with incremental in-memory volume assembly and clean scan rollover so lowest-tilt sweeps render within seconds; pure-Python Archive II/bzip2/gzip/message splitting plus Message 31 dual-pol decoding (reflectivity, velocity, correlation coefficient, ZDR, KDP and derived products), malformed-radial guards, VCP/sweep metadata and next-nearest-site helper.
- `satellite.py` — GOES-19 ABI Band 13 (Clean IR) and Band 02 (Visible) overlays from `s3://noaa-goes19/` aligned to the radar viewport, plus GLM lightning layer support; explicit unavailable states when offline or decoder libraries are absent.
- `lightning.py` — GOES-19 GLM / strike density ingestion and rolling lightning-jump rate spike detection per storm cell and watch-list radius.
- `colormap.py` — NWS/GR-style color ramps for every `RadarProduct` (reflectivity, velocity, correlation coefficient with TDS drop highlighting, ZDR, KDP, echo top, VIL, hydrometeor class), nodata/RF purple handling and legends used by 2D and 3D views. Missing data is transparent.
- `storm_cells.py` — tracked cell detection with motion vectors, 15/30/45/60-minute fan cones, VIL, MESH, gate-to-gate shear, CC-drop flag, lightning-jump rate and watch-list ETA impacts.
- `tools/build_storm_pack.py` — reproducible historical pack builder (MetPy only at build time). See `DATA_SOURCES.md`.
- Offline pack lives in `mist_weather/data/storm_pack/`.

### Renderers (`mist_weather/render/`)

- `gl_volume.py` — `VolumeRenderWidget(QOpenGLWidget)`: OpenGL 3.3 ray-marched 3D texture volume over a grid box with dual-field volume rendering (reflectivity isosurface tinted by velocity/azimuthal shear or CC), X/Y/Z clipping planes and an arbitrary vertical slice plane synced to the 2D RHI transect; lit 2D slice plane, orbit/overhead/side camera, altitude/pitch, threshold/elevation-lock controls, draggable slice, click picking, compass, product legend, mode/cinematic labels, and a `paintGL` QPainter overlay. Dynamic raymarch step budgeting and half-res interactive orbit with full-res settle keep frame cost within the 1080p profile budget. Emits `rendererFailed` on context/shader failure so UI can fall back. Records adapter/version and paint timings for profiling. Data View is the default; Cinematic adds lighting and illustrative cloud sprites, always labelled “illustrative — not measured”. Programs, VAOs and textures are released with a current context on frame swap, station change and teardown.
- `fallback.py` — `FallbackSliceWidget(QWidget)`: pure `QPainter` vertical slice of the same `slice_rgba` and quality data, with altitude/longitude axes, product legend, slice dragging and click-to-inspect; renders live volumes, dual-field slices and clipping planes with the same data as the GL path. Row 0 is the lowest height, flipped for screen Y-down rendering. No OpenGL, no GPU, no AI.
- `__init__.py` — exports the renderers and GL availability flag.

### AI (`mist_weather/ai/`, `mist_weather/ui/ai_pane.py`)

- `base.py` — `AIAdapter` abstraction, `validate_loopback_url()` (literal loopback only) and `validate_endpoint_url()` (loopback, private LAN/link-local/RFC1918, Tailscale `100.64.0.0/10` or `*.ts.net`, mDNS `*.local`; rejects public hosts, lookalikes, credentials, queries/fragments and non-http(s) schemes), cancellation, stream chunk types and `make_adapter()` for Ollama plus OpenAI-compatible providers (LM Studio, llama-server, vLLM, OpenAI-compatible).
- `ollama.py` — Ollama `/api/tags`, chat streaming and connection test with strict NDJSON parsing, partial UTF-8/line handling, cancellation and response closing.
- `lmstudio.py` — OpenAI-compatible `/models` and `/chat/completions` streaming and connection test with strict SSE parsing (multi-line data, keepalives, incomplete/malformed stream rejection), cancellation and response closing.
- `tools.py` — typed read-only tools over snapshot/supplemental/saved-city summaries/live radar/pack: forecast periods, dry-window calculation, preset solver, gap explanation, scan selection inspection, official alerts, current conditions, daily forecast, supplemental metrics, saved-city comparison, live radar summary, tracked storm cells (dBZ, VIL, MESH, shear, CC drop, lightning-jump, motion cones), watch-list impacts/ETA, SPC Day 1-3 outlooks/MDs/watches/LSRs, nearest WFO AFD excerpts and radar feed staleness/offline status. Arguments are schema-validated and unknown args rejected; no shell, browsing, private files or writes. Feed facts carry `grounded`/`stale` flags.
- `desk.py` — orchestrates the question: official-warning intent bypasses AI; a deterministic answer is always computed; if AI is enabled and reachable, the model request uses a compact bounded snapshot/tools and can stream tokens (`answer_stream`). The result is validated; any invented number, invalid citation, wrong place/time, dropped disclosure, fabricated warning/hazard claim, radar metric claim while the radar feed is stale/offline, malformed stream, timeout or failure falls back to the deterministic answer with citations. Citation actions target period keys, scan IDs or source URLs. Deterministic intents cover morning brief, storm threat check, saved-city comparison and weekly severe summary.
- `mcp_server.py` — opt-in local read-only MCP server (JSON-RPC 2.0 over stdio or loopback HTTP) exposing `get_live_weather_snapshot`, `get_active_alerts`, `get_tracked_storm_cells`, `get_watchlist_impacts` and `get_spc_and_afd_summary`. Off by default; enabled with `mist-weather --mcp` / `--mcp-http` or `mcp_enabled` in config. No writes, no public bind.
- `ui/ai_pane.py` — collapsible desk with quick-action chips, quick questions, model bar/settings, streaming preview card, cancellation, safe markdown-to-rich-text escape/render (no raw HTML/external images), answer cards, citation actions and stale-chunk filtering.

### UI (`mist_weather/ui/`)

- `app.py` — QApplication bootstrap, platform selection (XWayland/xcb on Wayland with DISPLAY), theme, icon, `--home`/`--replay`/`--location`/`--minimized`/`--smoke` startup, smoke cleanup.
- `main_window.py` — shell: top bar (brand, workspace tabs, location selector, Offline, AI Desk, Settings, Present, Refresh), stacked workspaces, collapsible AI pane, shared timeline dock (transport controls, cursor, missing-slot label), presentation bar with mode and sources, status bar, shortcuts, `SettingsDialog`, `LocationDialog` (async search with generation filtering), tray menu/notifications, and polling timers (alerts/radar/forecast).
- `today.py` — Today workspace: sample/replay banners, setup and unavailable states, current conditions, wind compass, pressure trend, environment/supplemental card, 48-hour charts, dry-window preset controls/results with source links, official alerts with lifecycle states, next rain/wind shift, highlighted hourly rows, daily outlook, freshness footer. Honours unit preferences.
- `radar_room.py` — thin compatibility shim re-exporting the public symbols of `ui/radar/`. The package (`canvas.py`, `layers.py`, `split_view.py`, `timeline.py`, `cross_section.py`, `controls.py`) implements live/replay layers with IEM/MRMS/GOES-19 overlays, GPU-accelerated 2D sweep projection and LUT colormapping with CPU fallback, dual-pol product selection with Nyquist dealiasing and CC-drop highlighting, synchronized dual-pane split view (REF+SRV, CC+ZDR, REF+KDP presets with locked pan/zoom/crosshair/time), an interactive A→B RHI cross-section slicer over all elevation tilts, cell tracker motion cones, alert/SPC/NWS overlay layers and click inspection, radar-site pins, legends and attribution.
- `storm_lab.py` — thin compatibility shim re-exporting `ui/storm_lab/`. The package (`viewport.py`, `controls.py`, `live_ingest.py`, `presets.py`) implements the live NEXRAD station selector/refresh/banner, historical source selector, live Level II/chunk → 3D voxel ingest with storm-cell cropping, view controls, camera/pitch, slice axis/slider, threshold, elevation lock, dual-field and clipping-plane controls synced to the Radar Room RHI transect, renderer fallback, GL/fallback stack, controller and inspector; stale live results are discarded and timers/workers stop on close.
- `cell_detail.py` — cell metrics, 15/30/45/60-minute motion cones, watch-list ETA banners and a 1-click “Open in 3D Storm Lab” trigger.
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
NOAA S3 ────► Live NEXRAD decoder (archive + chunks) ──┤
IEM TMS/WMS + MRMS S3 ──► live radar tiles / shear / MESH ──┤
GOES-19 ABI/GLM ──► satellite + lightning layers ──┤
                          └──► AI tools / deterministic analysis ──► AnswerCard citations
                                       │
                          SPC/NWS overlays + AFD ──► notify_rules / dispatch / MCP tools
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
