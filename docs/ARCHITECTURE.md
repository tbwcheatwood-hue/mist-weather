# MIST architecture

MIST is a native Qt/PySide6 desktop application with strict separation between data contracts, providers, analysis, rendering, AI and UI.

## Process and threading model

One Qt GUI process. No server, no daemon, no web view.

- **UI thread:** Qt widgets, painting (OpenGL + QPainter overlay), state signals. Never performs network I/O, archive decoding, pack loading or model calls directly.
- **Background workers:** `state._Worker` (a `QThread`) runs provider fetches, storm-pack loads, AI calls and connection tests. Each asynchronous request carries a monotonically increasing token; stale results are discarded. Changing place or starting a new question invalidates earlier work, so old-place data or old answers cannot land late.
- **Decoding cache:** `StormPack` keeps a bounded LRU of decoded volumes (`max_cached=6` in the app, 2 in the pack test), with peak cache byte accounting. The UI holds only the current frame volume; stale scrub decodes are cancelled/discarded.
- **AI cancellation:** adapters stream responses and check a cancel event; closing the desk or switching place cancels in-flight generation.

## Shared contracts (`mist_weather/contracts.py`)

Defined once and consumed by every workspace:

| Contract | Purpose |
| --- | --- |
| `WeatherSnapshot` | Station/place, current observation, hourly and daily periods, forecast/observation freshness, provenance, mode (`live`, `cached`, `sample`, `unavailable`), sample flag and alerts reference. |
| `OfficialAlert` / `AlertFeed` | Stable alert ID, event/headline, issuing authority, area, issue/expiration/onset times, status, instructions, optional geometry, source URL, mode, fetch time, and feed state (`fresh`, `stale`, `unavailable`, `sample_not_checked`, etc.). |
| `RadarScan` / `RadarSweep` | Station, site elevation, scan time, volume ID, product, sweep angles, gate geometry, source IDs and provenance. |
| `DerivedVolume` | Gridded dBZ array `[z, y, x]` with NaN missing, `quality` mask (`QUALITY_NONE=0`, `QUALITY_GATE=1`, `QUALITY_GRIDDED=2`), per-voxel gate metadata, composite + composite quality, bounds and constants. |
| `VolumeSample` | Inspector result: value, quality classification/label, lat/lon/height, gate metadata, derivation text, contributing scan, `in_grid`. |
| `DataProvenance` | Stable ID, source, product, place, units, valid/acquisition time, fetch time, mode, URL, notes. |
| `TimelineCursor` | Ordered frame refs (including explicit missing refs), current index, present/missing helpers, stepping with or without landing on gaps, playback interval. One instance is shared by Radar Room, Storm Lab, the timeline dock and AI gap tools. |
| Answer / citation objects (`ai/desk.py`) | Answer text/headline, source (`deterministic` or `local_model`), validation status, highlight period keys, citations with typed actions (`select_period`, `select_scan`, `show_periods`, `open_url`, etc.). |

Conventions:

- **Units:** °F, mph, inHg, miles, °, km; radar reflectivity is **dBZ**. Units are carried in provenance and shown in the UI.
- **Time:** timezone-aware UTC datetimes everywhere in the core; localized only for display using the place's IANA timezone. Sample fixture dates are generated relative to the current date so the demo remains in the afternoon/next-afternoon window; UK-style “best window” labels include local date.
- **Missing masks:** `None`/NaN/quality 0 are preserved end to end. Zero is a real value only when supplied as zero.
- **Stable IDs:** NWS URLs / `test-hourly:<start>` for forecast periods; alert IDs from NWS; `KTLX-YYYYMMDD-HHMMSS` for scan frames; pack file hashes in `SHA256SUMS.json`.
- **Modes:** `live`, `cached`, `sample`, `replay`, `unavailable` are explicit on each record and labeled in the UI. Historical replay data never masquerades as current alerts or live observations.

## Modules

### Providers (`mist_weather/providers/`)

- `places.py` — built-in places (Denver, Seattle, Miami, New York, Moore) plus the fictional `sample-cedar-valley`. Places and favorites are local.
- `nws.py` — NWS API client: `/points`, hourly/daily forecast, nearest-station latest observation, active alerts; timeouts, bounded retries, User-Agent, partial-feed handling, normalization to contracts, provenance and source IDs.
- `cache.py` — `MistCache`: SQLite settings and metadata plus response cache under `~/.local/share/mist-weather` (or `MIST_HOME`). Scan arrays and large data stay outside SQLite. `default_data_dir()` resolves the data dir.
- `fixtures.py` — fictional Cedar Valley forecast/observation fixture; dates anchored to the current local day for the signature demo, including a deliberate missing 4 PM PoP.

### Analysis (`mist_weather/analysis/`)

- `dry_window.py` — deterministic two-hour dry-window ranking. Algorithm:
  1. Select the target afternoon (12:00–18:00 local, hours 12–17). If the current local time is after 18:00, use the next local day and say the current afternoon has passed. During the afternoon, candidate windows must start at or after the current local hour.
  2. Group hourly periods by local hour. Missing hours are not zero. Windows are contiguous pairs (h, h+1) where both periods exist and both have a rain-chance value.
  3. Rank candidates by lowest **maximum** hourly PoP, then lowest **mean**, then earliest local start (deterministic index order).
  4. Emit all candidates, omitted hours/windows with reasons, used period keys, caveat (“lowest forecast rain chance, not a guarantee of dry conditions”), next-afternoon note when relevant, sample-data note, and source URL. It never combines hourly percentages into a two-hour probability.
- `alerts.py` — alert lifecycle normalization: active, updated, cancelled, replaced, expired, no-alert-returned, feed-unavailable, alert without geometry. Archived/historical alerts are never counted as current. Feed freshness and API availability are independent of weather.
- `snapshot.py` — builds compact, validated structured snapshots for AI and citation validation.

### Radar pack (`mist_weather/radar/`, `tools/build_storm_pack.py`)

- `pack.py` — `StormPack` reads manifest and SHA256SUMS, exposes frames, cursor factory, bounded LRU frame loading, `sample_volume()` and `sample_composite()`. Sampling returns measured/estimated/outside quality, gate metadata and derivation. `grid_latlon()` maps grid indices to lat/lon.
- `colormap.py` — fixed dBZ → RGBA map used by 2D and 3D views. Missing data is transparent.
- `tools/build_storm_pack.py` — reproducible pack builder (MetPy only at build time). See `DATA_SOURCES.md`.
- Offline pack lives in `mist_weather/data/storm_pack/`.

### Renderers (`mist_weather/render/`)

- `gl_volume.py` — `VolumeRenderWidget(QOpenGLWidget)`: OpenGL 3.3 ray-marched 3D texture volume over a grid box, with a lit 2D slice plane, orbit/overhead/side camera, altitude control, draggable slice, click picking, compass, dBZ legend, mode/cinematic labels, and a `paintGL` QPainter overlay. Emits `rendererFailed` on context/shader failure so UI can fall back. Records adapter/version and paint timings for profiling. Data View is the default; Cinematic adds lighting and illustrative cloud sprites, always labeled “illustrative — not measured”.
- `fallback.py` — `FallbackSliceWidget(QWidget)`: pure `QPainter` vertical slice of the same `slice_rgba` and quality data, with altitude and longitude axes, dBZ legend, axis labels, slice dragging and click-to-inspect. Row 0 of the slice is the lowest height, so the image is flipped for screen Y-down rendering. No OpenGL, no GPU, no AI.
- `__init__.py` — exports the renderers and GL availability flag.

### AI (`mist_weather/ai/`)

- `base.py` — `AIAdapter` abstraction, `validate_loopback_url()` (literal `127.0.0.1`, `localhost`, `::1` only), cancellation and errors.
- `ollama.py` — Ollama `/api/tags`, chat streaming and connection test.
- `lmstudio.py` — LM Studio OpenAI-compatible `/models` and `/chat/completions` streaming and connection test.
- `tools.py` — typed read-only tools over the snapshot/pack: forecast periods, dry-window calculation, gap explanation, scan selection inspection. No shell, browsing, private files or writes.
- `desk.py` — orchestrates the question: official-warning intent bypasses AI; deterministic answer is always computed; if AI is enabled and reachable, the model request is made with structured snapshot/tools, then the answer is validated. Any invented number, invalid citation, wrong place/time, timeout or failure falls back to the deterministic answer with citations. Citation actions target period keys, scan IDs or source URLs.
- `analysis/snapshot.py` — compact context builder.

### UI (`mist_weather/ui/`)

- `app.py` — QApplication bootstrap, platform selection (XWayland/xcb on Wayland with DISPLAY), theme, icon, `--smoke` exit.
- `main_window.py` — shell: top bar (brand, workspace tabs, mode pill, Offline, AI Desk, Present, Refresh), stacked workspaces, collapsible AI pane, shared timeline dock (transport controls, cursor, missing-slot label), presentation bar with mode and sources, keyboard shortcuts, status bar.
- `today.py` — Today workspace: sample banner, current conditions, metric grid with units and freshness, official alerts, next rain/wind shift, highlighted hourly rows, daily outlook, freshness footer.
- `radar_room.py` — Radar Room: vector basemap, reflectivity compositing, shared cursor, blank missing frame overlay, pan/zoom/place pin, inspect, opacity, compare split, alert geometry layer, legend and attribution.
- `storm_lab.py` — Storm Lab: controls (view, camera, vertical slice, renderer fallback, offline pack card), GL/fallback stack, controller, inspector.
- `ai_pane.py` — collapsible AI Weather Desk with quick questions, answer cards, deterministic/model badges, citations/actions, settings dialog, busy/cancel state, read-only footer.
- `widgets.py` — `TimelineBar` (shared cursor, missing slot label), `Pill`, `BrandMark`, `Card`, `logo_pixmap`.
- `theme.py` — ink navy, graphite, white text, thin amber accent; optional reduced motion and accessible palette settings.

### State (`mist_weather/state.py`)

`AppState` is the single QObject shared by every workspace. It owns the cache, provider, storm pack, shared cursor, current snapshot/alerts, workspace, selection/slice, playback timer, offline setting, AI configuration and conversation answer. Signals: `snapshotChanged`, `weatherBusy`, `cursorChanged`, `frameChanged`, `frameVolumeChanged`, `sliceChanged`, `selectionChanged`, `highlightPeriodsChanged`, `selectedPeriodChanged`, `workspaceChanged`, `presentationChanged`, `aiBusy`, `answerReady`, `aiConfigChanged`, `offlineChanged`, `playingChanged`, `statusMessage`.

Key rules enforced in state:

- `load_place()` immediately clears snapshot, alerts, highlights, selection, storm volume and AI conversation, increments tokens, and marks loading. Foreground never shows old-place or sample data for a new live place.
- Offline mode uses only cached weather; absence produces explicit unavailable states, not sample fallback.
- `set_cursor_index()` clears the displayed volume and inspector when the cursor lands on a missing slot; the timeline shows the explicit gap and no smoothed frame is generated.
- AI questions carry the current snapshot/frame/slice; citations are applied by the main window to move workspace, cursor, period or URL.

## Data flow

```
NWS API ──► NWSProvider ──► WeatherBundle (snapshot + AlertFeed)
                                 │ cache (SQLite metadata/responses)
                                 ▼
                     AppState ──► Today / Radar Room / AI pane
                         │
KTLX pack ──► StormPack ─┼──► TimelineCursor ──► Radar Room / Storm Lab / TimelineBar
                         │
                         └──► AI tools / deterministic analysis ──► AnswerCard citations
```

## Storage layout

`~/.local/share/mist-weather/` (`MIST_HOME` overrides; installer sets its own `app/`, `venv/`, `bin/` here too):

- `mist.db` — SQLite settings and cache metadata
- cached provider responses and places/favorites
- `app/`, `venv/`, `bin/` — only for the user-level install
- Storm pack stays read-only inside the installed package copy

No data is shared with other applications or projects. MIST's installer writes only its own files, menu entry, icon, Desktop shortcut and `~/.local/bin/mist-weather`.

## Testing architecture

- `tests/test_providers.py` — NWS parsing, freshness, caching, partial/outage, timezone and DST behavior, cache/stale/offline.
- `tests/test_alerts.py` — alert lifecycle and feed states, no-geometry alerts, replay never current.
- `tests/test_dry_window.py` — ranking, gaps, ties, afternoon rollover, no-PoP-not-zero.
- `tests/test_radar_pack.py` — checksums, pinned sources, scan times, masks, missing slot, sampling, bounded cache, independent reference tolerance.
- `tests/test_ai_trust.py` — dry-window answers, citations, invented numbers/citations fallback, wrong place/time, timeouts, loopback-only enforcement; opt-in real Ollama test.
- `tests/test_render.py` — colormap, fallback, slice geometry and opt-in real GL context check.
- `tests/test_today_ui.py`, `tests/test_radar_room.py` — workspace UI behavior.
- `tests/test_state_ui.py` — end-to-end main-window checks: dry-window highlights/citations, place-switch clearing, gap citation jump, measured-value inspector, missing-slot clearing, forced fallback, presentation view.
- `tools/profile_storm.py` — repeatable frame timing/profile capture.
- `tools/capture_screenshots.py` — real window captures and citation-jump assertion; uses a temporary `MIST_HOME` so user data is untouched.
