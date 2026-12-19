# MIST — Meteorological Insight and Sky Tracking

**Open MIST for a ten-second forecast. Stay to follow live radar, fly around a real storm, slice through it, and understand what you are seeing.**

MIST is a standalone, Linux-first native weather workstation built with PySide6, NumPy and a real OpenGL 3.3 viewport. It runs in **LIVE** mode by default, against real locations and keyless data sources. No API key, account, subscription, telemetry or demo data is required. It combines four connected workspaces:

- **Today** — current conditions, environment metrics, 48-hour charts, hourly timeline, multi-day outlook, official alerts, the next rain/wind shift, and an outdoor dry-window solver with saved activity presets.
- **Radar Room** — live observed and nowcast radar tiles over a dark basemap, live official alert polygons, nearest radar-site pins, click-to-inspect, plus the bundled KTLX replay pack with two-frame comparison and explicit missing-slot handling.
- **Storm Lab** — a live NEXRAD Level II volume for the nearest WSR-88D sites, with VCP, sweeps, threshold, slice and inspector controls in 3D or a 2D fallback; the bundled 20 May 2013 Moore, Oklahoma KTLX replay pack is selectable as a historical storm.
- **AI Weather Desk** — a collapsible guide that explains what the code calculated, with streaming token output, quick actions and citations back to the exact forecast period, scan or data selection. Local or private-network models are optional; deterministic code always calculates the answer.

The header and each of Today, Radar Room and Storm Lab have a location switcher. Change the location in any one of them and every tab follows at once.

## Screenshots

All captures are real 1500×950 PNGs from the running MIST window, refreshed after the live upgrade. Storm Lab captures composite the live OpenGL framebuffer so the legend, mode label and compass overlay appear as they do on screen. Regenerate them with `QT_QPA_PLATFORM=xcb .venv/bin/python tools/capture_screenshots.py`.

| Today — dry-window demo | Storm Lab — real KTLX data |
| --- | --- |
| ![Today with the dry-window answer and two highlighted periods](screenshots/01-today-dry-window.png) | ![Storm Lab Data View on the RTX 3050 with a measured gate selected](screenshots/04-storm-lab-data.png) |
| **Radar Room — real scan replay** | **Radar Room — explicit missing slot and gap answer** |
| ![Radar Room showing the KTLX replay with an inspected composite value](screenshots/02-radar-room-replay.png) | ![Radar Room showing a missing slot and the gap explanation with citations](screenshots/03-radar-room-gap-answer.png) |
| **Cinematic View — clouds labelled illustrative** | **2D fallback — no GPU required** |
| ![Storm Lab Cinematic View with illustrative clouds](screenshots/05-storm-lab-cinematic.png) | ![Storm Lab 2D fallback slice](screenshots/06-storm-lab-fallback.png) |
| **Today — live data for Denver** | **Presentation view — controls hidden, provenance kept** |
| ![Today showing live conditions, forecasts and alerts state for Denver](screenshots/07-live-denver-today.png) | ![Presentation view with mode, sources and timeline still visible](screenshots/08-presentation-view.png) |

**Status:** current source is published on GitHub at [tbwcheatwood-hue/mist-weather](https://github.com/tbwcheatwood-hue/mist-weather). No packaged release artifact or hosted service exists yet. Verification on this host is recorded in [`docs/VERIFICATION.md`](docs/VERIFICATION.md).

---

## Quick start

### Run from source

```bash
git clone https://github.com/tbwcheatwood-hue/mist-weather.git
cd mist-weather
./setup-dev.sh          # creates .venv and installs requirements-dev.txt
./run.sh                # starts MIST in LIVE mode at your saved/home location
```

You can also download a ZIP from GitHub and run the same commands inside the extracted folder.

`setup-dev.sh` needs network access once to pip-install PySide6, NumPy, Requests, pytest and (for rebuilding the storm pack) MetPy. Runtime weather calls also need network access; the bundled replay pack and offline mode do not. A fresh first run seeds **Denver, CO** as a real LIVE home location; no sample or fixture data is shown unless you explicitly request demo/replay mode.

Useful commands:

```bash
./run.sh --check                             # environment, pack, GPU and optional model status
./run.sh --location 30132                    # live geocoding at startup: ZIP, "City, ST" or "lat, lon"
./run.sh --place denver-co                   # start at a saved or built-in place ID
./run.sh --demo --offline                    # explicit REPLAY MODE with the labelled sample city/pack
./run.sh --demo --offline --no-3d            # force the 2D vertical-slice fallback
./run.sh --minimized                         # start minimized (to tray when available)
./run.sh --home /path/to/data                # override the runtime data directory
./run.sh --smoke                             # open, wait briefly for data, then exit
```

Other CLI flags: `--offline` (cached weather only), `--version`, `--help`.

### Install for the current Linux user

From the cloned or downloaded `mist-weather` folder:

```bash
./install-linux.sh
```

This is a **user-level** install only — it never uses `sudo` and touches no other application:

| What | Where |
| --- | --- |
| App code copy + bundled data | `~/.local/share/mist-weather/app/` |
| Dedicated virtual environment | `~/.local/share/mist-weather/venv/` |
| Launcher | `~/.local/share/mist-weather/bin/mist-weather` and `~/.local/bin/mist-weather` |
| Menu entry | `~/.local/share/applications/mist-weather.desktop` |
| Desktop shortcut | `~/Desktop/mist-weather.desktop` |
| Icon | `~/.local/share/icons/hicolor/scalable/apps/mist-weather.svg` |
| Runtime database and caches | `~/.local/share/mist-weather/` (`MIST_HOME` overrides) |
| Settings | `~/.config/mist-weather/config.json` (`XDG_CONFIG_HOME` or `MIST_CONFIG_PATH` overrides) |

The installer creates a fresh virtual environment and sets `MIST_HOME` to its own data directory. It does not start, configure or download an AI model and it never fetches weather data during install. Re-running it updates the installed code in place while keeping settings and cached weather.

```bash
./install-linux.sh --uninstall    # removes code, venv, launcher, menu entry, shortcut, icon
                                 # keeps cached weather/settings; remove the data dir to clear those
```

`install-linux.sh` is the root convenience wrapper for [`packaging/install-linux.sh`](packaging/install-linux.sh).

### Requirements

- Linux with a graphical session (X11, or Wayland with XWayland — MIST selects `QT_QPA_PLATFORM=xcb` on Wayland when `DISPLAY` is present, so `QOpenGLWidget` can start). Other platforms are untested.
- Python 3.10 or newer (`python3 -m venv` support required). Verified here on Python 3.14.4, Ubuntu 26.04.1.
- Network access to `api.weather.gov` for live forecasts, observations and alerts; `api.open-meteo.com` / `air-quality-api.open-meteo.com` for enrichment and forecast fallback; geocoding services when you search for a new city; and RainViewer, IEM, Esri/OSM and NOAA S3 for live radar/basemap tiles. All are keyless.
- Optional: an OpenGL 3.3 GPU for Storm Lab's 3D view. Without one, MIST falls back to a 2D vertical slice; official alerts, Today and Radar Room do not need a GPU.
- Optional: a local or private-network model server (Ollama, LM Studio, llama-server, vLLM or an OpenAI-compatible server). The app is fully usable with AI off.

---

## Modes and the signature demo

MIST has two top-level modes:

- **LIVE (default):** real saved locations, live or cached NWS/Open-Meteo data, live radar and live NEXRAD. Fixture cities and 2013 storm timestamps are never shown in LIVE mode; selecting a sample place automatically switches to REPLAY.
- **REPLAY (`--demo`, `--replay`, or the sample city in the location selector):** explicit non-live mode for the fictional sample city, the KTLX historical pack and the signature dry-window demo. The amber banner and `SAMPLE DATA` / `REPLAY` labels state this plainly.

Try the signature demo:

1. **Today:** open the place selector and choose **Sample: Cedar Valley (fixture data)**, or start with `./run.sh --demo`. The amber banner and `SAMPLE DATA` pill state that the city is fictional and none of its forecast or observations are live. In the AI Weather Desk ask: **“What's the driest two-hour window this afternoon?”**

   MIST ranks complete contiguous afternoon windows by lowest maximum hourly precipitation probability, then lowest mean, then earliest local start. It highlights both forecast periods in the hourly timeline, shows both rain chances, and says “lowest forecast rain chance”, not guaranteed dry. Missing hours are shown as omitted with the reason; MIST never treats a missing hour as 0% and never multiplies hourly percentages into an invented two-hour probability.

   On this fixture, the answer is **2:00 PM–4:00 PM** with **5%** and **10%**. The 4 PM rain chance is deliberately missing, so the 2–4 PM and 3–5 PM windows are omitted.

   Outdoor presets add limits for rain chance, wind/gust, low/high temperature and minimum duration: **Yard / Mowing**, **Dog Walk**, **Commute**, **Outdoor Project / Grilling**, and **Custom**. Rejections are reported honestly, including missing wind or temperature data.

2. **Storm Lab:** select **Storm Lab** and switch the source from **Live NEXRAD (latest scan)** to **Historical Storm Replays**. The pinned offline pack contains four real KTLX scans from 20 May 2013 (20:12:29, 20:20:58, 20:29:28 and 20:38:00 UTC) and an explicit missing slot at 20:16:43 UTC. Tilt from overhead to a side view, drag the amber slice base, and click the slice to inspect a value. The inspector shows the value in dBZ, height (km MSL), scan time, source ID and whether the voxel is **measured at a radar gate**, **estimated by gridding**, or **outside coverage** with the derivation.

3. **Gap explanation:** step to 20:16:43 UTC. The map goes blank and the inspector shows no value — no repeated or smoothed frame is shown. Ask **“Why is there a gap here?”** Click the citation **“Go to next available scan 20:20:58 UTC”**; MIST switches to Storm Lab at that scan with the same slice.

4. **Offline:** disconnect the network (or start with `--offline`). The bundled storm still plays, the sample city still works, and cached weather still shows its age. A network-independent radar archive does not make historical alerts current: archived replay never displays historical alerts as live warnings. Missing alert coverage is shown as “not checked” or “unavailable”, never as an all-clear.

5. **Presentation view:** press `Present` (or `F11`; `Esc` exits). The top bar, AI pane, Storm Lab controls and timeline controls hide. The mode label, sources, OpenGL mode label, data inspector and shared timeline stay visible.

---

## Workspaces and daily-driver features

### Shell, locations and settings

- **Locations dialog** (`Locations` button or `Ctrl+L`): search live geocoding by US ZIP, `"City, ST"` or `"lat, lon"`; add and switch; set home; pin/unpin; reorder; delete. Saved locations and nearest radar sites persist in `config.json`. Search runs off the UI thread and stale responses are discarded.
- **Settings dialog** (`Settings` button or `Ctrl+,`): temperature (°F/°C), wind (mph/km/h/m/s), pressure (inHg/hPa), distance (mi/km), precipitation (in/mm); polling intervals for alerts, radar and forecast/current; AI provider/base URL/model/timeout; notification toggles for Warnings, Watches and Advisories (Advisories off by default); system tray, minimize-to-tray and close-to-tray options.
- **Polling:** background timers refresh alerts (default 120 s), live radar (300 s) and forecast/current data (600 s) only in online LIVE mode. They stop in offline, replay or on exit. `MIST_DISABLE_POLLING=1` disables them for testing.
- **Tray:** available when the desktop provides a system tray. Menu actions: **Show MIST**, **Quick Refresh**, **Quit**. `MIST_DISABLE_TRAY=1` disables tray creation. Notifications are sent only for fresh LIVE alerts that are new or upgraded, filtered by policy; missing notification tools never raise.
- **Keyboard shortcuts:** `Ctrl+1/2/3` Today/Radar Room/Storm Lab, `Ctrl+R` or `F5` refresh, `F11` presentation, `Esc` exit presentation, `Ctrl+Shift+A` toggle AI Desk, `Ctrl+Shift+O` toggle Offline, `Ctrl+L` locations, `Ctrl+,` settings.
- Closing the window cancels timers, waits for background workers and closes state cleanly. Window geometry and maximized state are remembered.

### Today

- Current conditions with station ID, observation time and data age, localized to the place timezone; units follow Settings.
- Wind compass, pressure trend, and an **Environment** card with US AQI category, PM2.5, ozone, UV index, sunrise, sunset, daylight duration, and 24 h / 48 h precipitation when Open-Meteo supplies them. Missing fields show `—`, never zero.
- **48-hour trends** drawn with `QPainter`: temperature, rain chance, and wind/gust; missing periods appear as gaps.
- Next shift in rain or wind over the next 24 hours; missing hourly values are named and skipped.
- Hourly timeline with temperature, rain chance, short forecast and wind/gusts; missing rain chance is shown as `—`, never `0%`.
- Multi-day forecast when the provider supplies it.
- Official alerts remain visible with the AI pane closed. Forecast, observation and alert freshness are separate.
- Outdoor window solver card with activity preset selection, editable limits, Apply, Save, honest rejected-window reporting, and hour highlights that can be driven by AI citations.
- When switching places, the previous place's snapshot, highlights, storm selection and AI conversation are cleared immediately; the old place is never shown as the new place's data. Routine refreshes for the same place keep the conversation.
- Sample/REPLAY mode states plainly that official alerts were **not checked** for the fictional city.

### Radar Room

- Three layer modes: **Reflectivity (dBZ) · replay** for the bundled KTLX scans; **Live location · official alerts** for alert polygons over the map; and **Live radar · observed + nowcast** for live tiles.
- Live radar uses keyless RainViewer past and nowcast composite frames, with one IEM NEXRAD composite frame as fallback when RainViewer fails. Tiles are cached on disk with bounded size and file count; the dark basemap comes from Esri World Dark Gray Base with an OSM fallback, and a built-in vector sketch is used when tiles are unavailable.
- Map layer toggles: Base Reflectivity, Alert Polygons, Saved Locations, Radar Sites, Labels. Pan, wheel zoom, saved-location pins, nearest radar-site markers, alert click-to-inspect, opacity, play/pause, frame stepping and Latest.
- Historical replay shares one cursor with Storm Lab and the timeline dock; each scan shows its acquisition time. The missing slot is drawn blank with a “FRAME MISSING — no observation displayed” card.
- Two-frame **Compare** mode with a draggable split line and per-side inspection; controls are labelled with text so replay never claims to be live.
- Live alert polygons come only from current alerts for the live location; historical alerts are never drawn as current. Clicking an alert shows its event, authority, area, times and original instructions.
- All live tile loading happens off the UI thread; stale or out-of-order tile frames are discarded and playback/timers stop when hidden or closed.

### Storm Lab

- **Live NEXRAD (latest scan)** mode: the nearest WSR-88D sites for the active location are listed; MIST finds the latest Level II object in NOAA's public S3 mirror, downloads it, and decodes it with a pure-Python Archive II / message decoder. Station selection, manual **Refresh live scan**, VCP, scan time, sweep/radial count and decode errors are shown. Live data requires online LIVE mode; failures are explicit and do not show historical data as live.
- **Historical Storm Replays** mode: the bundled KTLX 20 May 2013 super-resolution reflectivity pack, including its explicit missing slot and provenance.
- Real OpenGL 3.3 ray-marched 3D volume with camera presets, pitch, altitude, threshold and elevation-lock controls, reset view, and a lit vertical slice dragged in 3D or with the slice slider.
- Data inspector: value, quality classification, latitude/longitude, height km MSL, scan time, sweep/azimuth/range for measured gates, contributing scan, derivation text and units. The quality mask travels with the data; unknown space is blank, not clear air.
- **Data View** and **Cinematic View**. Cinematic adds illustrative clouds and lighting; it is labelled on the control chip, the 3D overlay and the inspector, and never draws measured cloud outlines, lightning or hazard boundaries.
- **2D fallback** uses `QPainter` only: a vertical slice of the same data and masks with click-to-inspect. Activate it with `--no-3d`, `MIST_NO_3D=1`, the fallback control, or automatically if OpenGL 3.3 cannot start.
- Rendering, downloading and decoding run off the UI thread; stale station/source results are discarded, and OpenGL programs, VAOs and textures are released on change/teardown.

### AI Weather Desk

- Deterministic code calculates; a local or private-network model may only rephrase. Without a model (the default), answers are generated from the calculation and sources.
- Quick actions: **Morning Brief**, **Storm Threat Check**, **Best Dry Window Today**, **Compare Saved Cities**, plus quick chips for **Why is there a gap?** and **Official alerts**. A model selector and **Models** button sit in the pane bar; settings include provider, base URL, model, timeout, Refresh models, Test and Save.
- Providers: **Ollama** (`http://127.0.0.1:11434`), **LM Studio** (`http://127.0.0.1:1234/v1`), **llama-server** (`http://127.0.0.1:8080/v1`), **vLLM** (`http://127.0.0.1:8000/v1`) and **OpenAI-compatible** (`http://127.0.0.1:8000/v1`). Ollama uses its native streaming API; the others use OpenAI-compatible `/models` and `/chat/completions` streaming.
- **Allowed endpoints:** loopback, private LAN (RFC1918/private/link-local), Tailscale (`100.64.0.0/10` or `*.ts.net`) and mDNS (`*.local`). Public internet hosts, credentials in URLs, malformed URLs, queries/fragments and non-`http`/`https` schemes are rejected. There is no silent cloud fallback and no background model download.
- **Streaming and cancellation:** answers stream token chunks into the pane; **Cancel** aborts the underlying request, ignores late chunks from superseded prompts and shows the deterministic answer with a stopped note. Malformed, incomplete or duplicate stream responses trigger safe fallback.
- The model receives a bounded compact snapshot (place, timezone, units, forecast periods, current selection/frame/slice, freshness, source IDs, saved-city summaries, live-radar status, supplemental metrics and alert summaries) plus the question and read-only tool results. Large snapshots and alert data are compacted to fit local context limits.
- Read-only tools: `get_forecast_periods`, `find_driest_two_hour_window`, `find_dry_window_preset`, `inspect_radar_selection`, `explain_radar_gap`, `get_official_alerts`, `get_current_conditions`, `get_daily_forecast`, `get_supplemental_metrics`, `compare_saved_locations`, `summarize_live_radar`. Arguments are schema-validated; tools have no shell, browsing, private-file access or write access, and the tool loop is bounded.
- Every number-bearing model answer is validated against the snapshot and tool results. An invented number or citation, a wrong place/time, a failed disclosure, a malformed stream, a timeout, an unreachable host or an unavailable model shows a deterministic answer with sources instead. Model markdown is escaped before rendering; only safe headings, lists, bold, inline code and `http(s)` links are displayed, with no external image loads or raw HTML.
- Official warnings bypass AI. Questions about warnings surface the issuing authority's instructions and source link; the model cannot issue, upgrade, downgrade, suppress or retime an alert.

---

## Trust and data rules

- **Times:** stored in UTC (`Z`) and localized in the UI with the place's IANA timezone. Forecast periods and scans show local and UTC times where relevant.
- **Missing is not zero:** missing hourly rain chance, missing observation fields, blank radar voxels, missing scans and unavailable API fields are distinct from zero or clear air.
- **Alerts:** each alert carries issuing authority, affected area, issue/expiration times, status and original instructions. Updates, cancellations, replacements, expiration and alerts without geometry are handled. “No active alerts returned for this location as of [time]” is shown separately from “Alert feed unavailable” and from sample mode's “not checked”. Notification dedup handles new, upgraded, cancelled and expired lifecycles without spamming.
- **Staleness:** every record has source, product, place, units, valid/acquisition time and fetch time. Forecasts, observations and alerts age independently, with explicit stale/unavailable states. Live screens never silently switch to sample data. Sample, replay, cached and live modes are labeled in the top bar and in presentation view.
- **Network:** data destinations are the NWS API (`api.weather.gov`); Open-Meteo forecast and air-quality APIs; geocoding (Open-Meteo, Zippopotam.us ZIP lookup, Nominatim fallback); live radar/basemap services (RainViewer, IEM, Esri, OpenStreetMap); and NOAA's public NEXRAD S3 mirror. If you enable AI, MIST also contacts the configured loopback/LAN/Tailscale/mDNS model endpoint. There is no telemetry, analytics or account. Saved places, settings and caches stay local.
- **Caching and recovery:** SQLite metadata and HTTP response bodies are cached locally with a bounded HTTP cache (256 entries / 64 MB default) and bounded tile caches (500 files / 32 MB per tile cache). Corrupt databases and config files are backed up and rebuilt safely; config writes are atomic. Offline mode uses only cached data and marks stale records clearly.
- **No warning authority:** MIST supplements official warning channels and does not replace them. It is not an official warning product and is not affiliated with or endorsed by NOAA or the NWS.

---

## Offline limits

- The bundled storm pack is **1.32 MB compressed** (about 4.0 MB decoded frame cache): four scans plus one explicit missing slot for a single station, region, product (reflectivity) and 26-minute window. It is not a general radar archive browser.
- In offline mode, Storm Lab and Radar Room in historical replay show only this pinned event. Live NEXRAD, live tiles and live alerts require network or prior cache; failures are explicit.
- Live radar tiles and live NEXRAD volumes are cached locally when fetched, but cache entries age out and are bounded in size. Clear weather can produce sparse live volumes, and the decoder reports empty/unsupported products honestly rather than inventing data.
- Live NEXRAD covers reflectivity products only — no radial velocity, dual-pol products, lightning, storm reports or hazard boundaries. The live basemap requires HTTP tiles or previously cached tiles; otherwise the schematic vector basemap is used.
- The **2D fallback** shows the vertical slice only; it does not draw the 3D volume.
- Built-in places (Denver, Seattle, Miami, New York, Moore) and the fictional sample city remain as convenient starters, but live geocoding lets you add any place. A new place with no network and no cached weather shows an unavailable state for forecast, observation and alerts. It never substitutes sample data for live data.
- Cached weather shows its age and stale status. Alerts with no cached feed are reported as unavailable, never all-clear.
- Local AI is optional and never required. The installer does not install a model; without a running local server MIST uses deterministic answers.
- No third-party map tiles are bundled in the repository. Runtime tiles are fetched from their providers and cached locally, subject to each provider's terms and attribution.

---

## Verified on this host

Full evidence, commands and limits are in [`docs/VERIFICATION.md`](docs/VERIFICATION.md). Summary:

- **Tests:** `211 passed, 2 skipped` in the offscreen suite. The two skips are the opt-in live Ollama and real OpenGL checks; the suite also passes with `-W error::ResourceWarning`. The real OpenGL check passes separately with `MIST_GL_TEST=1` on the host GPU (**12 passed** in `tests/test_render.py`). Live Ollama is verified separately with `MIST_TEST_OLLAMA=1` against a real local model; real LM Studio was not running and is fixture-tested only.
- **Audit hardening:** four parallel worktrees audited data/state/cache, radar/render, UI/threading/packaging and AI/security. Confirmed fixes cover stale worker/tile/volume results, main-thread callback delivery, cache/config recovery and bounds, timeouts/retries, OpenGL cleanup, stream cancellation/parsing, tool schema validation and endpoint checks.
- **Headless and packaging smoke:** `python -m mist_weather --help` exits 0; offscreen `MainWindow` starts and closes cleanly; `./run.sh --demo --offline --smoke` prints `MIST_smoke=ok`; temporary-HOME install, installed launcher `--check`, installed smoke and `--uninstall` pass.
- **Live smoke (ZIP 30132):** geocoding resolves Dallas, GA; nearest radar is KFFC; NWS + Open-Meteo snapshot merged with 156 hourly and 14 daily periods, fresh forecast/observation status and supplemental metrics; the latest KFFC Level II S3 key was found and the live volume decoded (VCP 35); RainViewer returned 4 live frames. A fresh home boots Denver, CO in LIVE mode with no sample data.
- **Hardware actually present:** 2× **NVIDIA GeForce RTX 3050 6 GB**, driver 595.112.07 — **not** an RTX 5060 Ti. No split-GPU scheduling or pooled VRAM is implemented or claimed.
- **Measured GPU profile** (`profile/storm_profile_1080p.json`, 1920×989 viewport, OpenGL 3.3, frame KTLX-20130520-202058): time to first frame 17.7 ms widget / 28.9 ms wall; steady `paintGL` CPU time median 0.67 ms, p95 1.11 ms; mean interval 20.8 ms across an event-loop poll (not a pure frame rate). Peak VRAM is **not attributed** by `nvidia-smi` for this process and is reported as `null`.
- **Real captures:** eight refreshed screenshots at 1500×950 on the X11/xcb platform, including live Denver from `api.weather.gov`, the real OpenGL viewport on the RTX 3050, the 2D fallback, and presentation view. Regenerate with `QT_QPA_PLATFORM=xcb .venv/bin/python tools/capture_screenshots.py`.
- **Offline pack:** four real KTLX Level II scans plus one missing slot, SHA-256 pinned source objects, checksums verified, sampled values checked against an independent MetPy polar-gate reference fixture and inspected in measured, gridded and outside-coverage cases.
- **Not verified:** an RTX 5060 Ti, 4K rendering, peak VRAM attribution, a real LM Studio server, live alert polygons during an active warning (fixture-tested only), Windows/macOS, and a published release (none was made).

### Local AI setup (optional)

1. Start Ollama, LM Studio, llama-server, vLLM or an OpenAI-compatible server on loopback, LAN, Tailscale or a `.local` host; load a model.
2. In MIST open **Settings** (or **AI Desk → Models / Guide settings**), choose the provider, press **Refresh models**, select a model, tick **“Use a local or LAN model for explanation”**, press **Test**, then **Save**.
3. Environment overrides: `MIST_OLLAMA_URL` (default `http://127.0.0.1:11434`) and `MIST_LMSTUDIO_URL` (default `http://127.0.0.1:1234/v1`). Public cloud URLs are rejected.
4. Turn AI off at any time; deterministic answers and citations continue to work.

---

## Data sources and attribution

See [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) for full provenance, processing and reuse notes.

- **Forecast, observations and alerts:** U.S. National Weather Service API, `https://api.weather.gov` (forecast gridpoint hourly forecast, nearest-station latest observation, active alerts by point). These are U.S. Government works; MIST identifies itself with a `User-Agent` (`MIST_WEATHER_USER_AGENT` overrides it). MIST is not endorsed by NOAA or the NWS.
- **Open-Meteo enrichment and fallback:** keyless `https://api.open-meteo.com/v1/forecast` supplies UV index, sunrise/sunset/daylight and precipitation totals, and acts as the forecast fallback when NWS gridpoints fail (alerts still come from NWS and are never overwritten); `https://air-quality-api.open-meteo.com/v1/air-quality` supplies US AQI, PM2.5 and ozone. Attribution: Open-Meteo (open-meteo.com), CC BY 4.0.
- **Geocoding:** Open-Meteo geocoding for city/state names; Zippopotam.us for US ZIP codes; OpenStreetMap Nominatim as a fallback. Searches send only the query and standard HTTP headers.
- **Live radar tiles and basemap:** RainViewer public weather-maps API and tile cache (past + nowcast composite frames, keyless); Iowa Environmental Mesonet NEXRAD tile cache as a single-frame fallback; Esri World Dark Gray Base basemap with OpenStreetMap standard tiles as fallback. Attribution is shown in the Radar Room footer; tiles are cached locally at runtime and not bundled.
- **Live NEXRAD:** NOAA NEXRAD Level II archive through the Unidata public S3 mirror (`https://unidata-nexrad-level2.s3.amazonaws.com/`), latest V06 reflectivity object for the selected station, decoded locally in Python. Data are U.S. Government works in the public domain.
- **Historical radar archive:** NOAA NEXRAD Level II, station **KTLX**, 20 May 2013, scans 20:12:29, 20:20:58, 20:29:28 and 20:38:00 UTC. Source objects come from the Unidata public S3 mirror `https://unidata-nexrad-level2.s3.amazonaws.com/2013/05/20/KTLX/`. File IDs, byte sizes and SHA-256 checksums are recorded in `mist_weather/data/storm_pack/manifest.json` and `SHA256SUMS.json`.
- **NOAA attribution:** NOAA National Centers for Environmental Information (NCEI) and NOAA National Weather Service. NEXRAD Level II data are U.S. Government works in the public domain. MIST redistributes small derived reflectivity grids, not raw archive files, and is not an official warning product.
- **Decoder:** MetPy 1.7.1 `Level2File` was used only by `tools/build_storm_pack.py` to decode the raw archive scans into the pinned pack. Live NEXRAD decoding uses MIST's own pure-Python decoder. MetPy is a development dependency of the pack builder, not a runtime dependency of the app.
- **Original work:** the MIST name, icon, theme, UI, vector basemap, renderers and deterministic analysis code are original to this project. No prior mockup branding, screenshots or assets are used; the earlier concept images were visual references only.
- **Dependencies:** PySide6 (LGPL-3.0), NumPy (BSD-3-Clause), Requests (Apache-2.0); development: pytest (MIT), MetPy (BSD-3-Clause). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## Project layout

```
mist-weather/
├── mist_weather/
│   ├── contracts.py          shared snapshot, alert, radar, config and AI contracts
│   ├── config.py             atomic config.json v2, saved locations, presets, safe coercion
│   ├── state.py              AppState, background workers, poll refresh and shared cursor
│   ├── cli.py                mist-weather CLI (--check, --location, --demo, --no-3d, --smoke …)
│   ├── providers/            NWS, Open-Meteo, geocoding/radar table, bounded SQLite/HTTP cache, fixtures
│   ├── analysis/             dry-window solver/presets, alert lifecycle, snapshot builder
│   ├── radar/                StormPack, live RainViewer/IEM tiles, live NEXRAD decoder, colormap
│   ├── render/               OpenGL 3.3 volume renderer + QPainter fallback
│   ├── ai/                   endpoint validation, streaming adapters, grounded tools, validation, desk
│   ├── ui/                   shell/settings/locations/tray, Today, Radar Room, Storm Lab, AI pane, widgets
│   ├── assets/               original MIST icon
│   └── data/                 storm pack, alert fixtures, sample-weather fixtures
├── tests/                    provider, alert, dry-window, radar, UI, AI-trust and opt-in live/GL tests
├── tools/                    build_storm_pack.py, profile_storm.py, capture_screenshots.py
├── packaging/                install-linux.sh
├── docs/                     architecture, data sources, verification
├── screenshots/              real application captures
├── profile/                  measured GPU profile JSON
├── install-linux.sh, run.sh, setup-dev.sh
```

Architecture notes are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Known limits and next steps

Not included: radial velocity or dual-pol radar products, GOES satellite loops, lightning/storm reports, route weather, model-vs-model comparison, flythrough export, and post-release planning aids beyond the dry-window presets. Public cloud AI endpoints are intentionally refused; only local, private LAN, Tailscale and mDNS model servers are allowed.

See [`docs/VERIFICATION.md`](docs/VERIFICATION.md) for what was tested, what was only fixture-tested, and what remains unverified.
