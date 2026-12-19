# MIST — Meteorological Insight and Sky Tracking

**Open MIST for a ten-second forecast. Stay to fly around a real storm, slice through it, and understand what you are seeing.**

MIST is a standalone, Linux-first native weather workstation built with PySide6, NumPy and a real OpenGL 3.3 viewport. It combines four connected workspaces:

- **Today** — current conditions, hourly timeline, multi-day outlook, official alerts, and the next meaningful rain/wind shift.
- **Radar Room** — a fast 2D reflectivity loop for the pinned storm, scan inspection, two-frame comparison, and a live alert layer when the alert feed is available.
- **Storm Lab** — a real 3D volume of the 20 May 2013 Moore, Oklahoma supercell from NOAA KTLX NEXRAD Level II data, with a draggable vertical slice, data inspector, Data View, Cinematic View and a 2D fallback.
- **AI Weather Desk** — a collapsible guide that explains what the code calculated, with citations back to the exact forecast period, scan or data selection. Local models are optional.

## Screenshots

All captures are real 1500×950 PNGs from the running MIST window. Storm Lab captures composite the live OpenGL framebuffer so the legend, mode label and compass overlay appear as they do on screen.

| Today — dry-window demo | Storm Lab — real KTLX data |
| --- | --- |
| ![Today with the dry-window answer and two highlighted periods](screenshots/01-today-dry-window.png) | ![Storm Lab Data View on the RTX 3050 with a measured gate selected](screenshots/04-storm-lab-data.png) |
| **Radar Room — real scan replay** | **Radar Room — explicit missing slot and gap answer** |
| ![Radar Room showing the KTLX replay with an inspected composite value](screenshots/02-radar-room-replay.png) | ![Radar Room showing a missing slot and the gap explanation with citations](screenshots/03-radar-room-gap-answer.png) |
| **Cinematic View — clouds labelled illustrative** | **2D fallback — no GPU required** |
| ![Storm Lab Cinematic View with illustrative clouds](screenshots/05-storm-lab-cinematic.png) | ![Storm Lab 2D fallback slice](screenshots/06-storm-lab-fallback.png) |
| **Today — live NWS data for Denver** | **Presentation view — controls hidden, provenance kept** |
| ![Today showing live NWS conditions, forecasts and alerts state for Denver](screenshots/07-live-denver-today.png) | ![Presentation view with mode, sources and timeline still visible](screenshots/08-presentation-view.png) |

**Status:** v0.1.0 source is published on GitHub at [tbwcheatwood-hue/mist-weather](https://github.com/tbwcheatwood-hue/mist-weather). No packaged release artifact or hosted service exists yet. Verified on Linux with the hardware and limits listed below and in [`docs/VERIFICATION.md`](docs/VERIFICATION.md).

---

## Quick start

### Run from source

```bash
git clone https://github.com/tbwcheatwood-hue/mist-weather.git
cd mist-weather
./setup-dev.sh          # creates .venv and installs requirements-dev.txt
./run.sh                # starts MIST
```

You can also download a ZIP from GitHub and run the same commands inside the extracted folder.

`setup-dev.sh` needs network access once to pip-install PySide6, NumPy, Requests, pytest and (for rebuilding the storm pack) MetPy. Runtime weather calls also need network access; the sample city, the bundled storm pack and offline mode do not.

Useful commands:

```bash
./run.sh --check                             # environment, pack, GPU and local-model status
./run.sh --offline --place sample-cedar-valley
./run.sh --offline --place sample-cedar-valley --no-3d   # force the 2D fallback
./run.sh --place denver-co                   # live NWS data for Denver
```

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
| Cache + settings at runtime | `~/.local/share/mist-weather/` (`MIST_HOME` overrides) |

The installer creates a fresh virtual environment and sets `MIST_HOME` to its own data directory. It does not start, configure or download an AI model.

```bash
./install-linux.sh --uninstall    # removes code, venv, launcher, menu entry, shortcut, icon
                                 # keeps cached weather/settings; remove ~/.local/share/mist-weather to clear those
```

`install-linux.sh` is the root convenience wrapper for [`packaging/install-linux.sh`](packaging/install-linux.sh).

### Requirements

- Linux with a graphical session (X11, or Wayland with XWayland — MIST selects `QT_QPA_PLATFORM=xcb` on Wayland when `DISPLAY` is present, so `QOpenGLWidget` can start). Other platforms are untested.
- Python 3.10 or newer (`python3 -m venv` support required). Verified here on Python 3.14.4, Ubuntu 26.04.1.
- Network access to `api.weather.gov` for live forecasts, observations and alerts.
- Optional: an OpenGL 3.3 GPU for Storm Lab's 3D view. Without one, MIST falls back to a 2D vertical slice; official alerts, Today and Radar Room do not need a GPU.
- Optional: Ollama or LM Studio on literal loopback. The app is fully usable with AI off.

---

## The signature demo

1. **Today:** open the place selector and choose **Sample: Cedar Valley (fixture data)**. The amber banner and `SAMPLE DATA` pill state that the city is fictional and none of its forecast or observations are live. In the AI Weather Desk ask: **“What's the driest two-hour window this afternoon?”**

   MIST ranks complete contiguous two-hour afternoon windows by lowest maximum hourly precipitation probability, then lowest mean, then earliest local start. It highlights both forecast periods in the hourly timeline, shows both rain chances, and says “lowest forecast rain chance”, not guaranteed dry. Missing hours are shown as omitted with the reason; MIST never treats a missing hour as 0% and never multiplies hourly percentages into an invented two-hour probability.

   On this fixture, the answer is **2:00 PM–4:00 PM** with **5%** and **10%**. The 4 PM rain chance is deliberately missing, so the 2–4 PM and 3–5 PM windows are omitted.

2. **Storm Lab:** select **Storm Lab** and scrub the shared timeline. The pinned offline pack contains four real KTLX scans from 20 May 2013 (20:12:29, 20:20:58, 20:29:28 and 20:38:00 UTC) and an explicit missing slot at 20:16:43 UTC. Tilt from overhead to a side view, drag the amber slice base, and click the slice to inspect a value. The inspector shows the value in dBZ, height (km MSL), scan time, source ID and whether the voxel is **measured at a radar gate**, **estimated by gridding**, or **outside coverage** with the derivation.

3. **Gap explanation:** step to 20:16:43 UTC. The map goes blank and the inspector shows no value — no repeated or smoothed frame is shown. Ask **“Why is there a gap here?”** Click the citation **“Go to next available scan 20:20:58 UTC”**; MIST switches to Storm Lab at that scan with the same slice.

4. **Offline:** disconnect the network (or start with `--offline`). The bundled storm still plays, the sample city still works, and cached weather still shows its age. A network-independent radar archive does not make historical alerts current: archived replay never displays historical alerts as live warnings. Missing alert coverage is shown as “not checked” or “unavailable”, never as an all-clear.

5. **Presentation view:** press `Present` (or `F11`; `Esc` exits). The top bar, AI pane, Storm Lab controls and timeline controls hide. The mode label, sources, OpenGL mode label, data inspector and shared timeline stay visible.

---

## Workspaces in detail

### Today

- Current conditions with station ID, observation time and data age, localized to the place timezone; units are shown on each reading.
- Next shift in rain or wind over the next 24 hours; missing hourly values are named and skipped.
- Hourly timeline with temperature, rain chance, short forecast and wind/gusts; missing rain chance is shown as `—`, never `0%`.
- Multi-day forecast when the provider supplies it.
- Official alerts remain visible with the AI pane closed. Forecast, observation and alert freshness are separate.
- When switching places, the previous place's snapshot, highlights, AI conversation and storm selection are cleared immediately; the old place is never shown as the new place's data.
- Sample mode states plainly that official alerts were **not checked** for the fictional city.

### Radar Room

- 2D column-maximum reflectivity for the selected historical scan, with a dBZ legend and “Reflectivity, not rainfall rate” label.
- Shared time cursor with the rest of the app; each scan shows its acquisition time. The missing slot is drawn blank with a “FRAME MISSING — no observation displayed” card.
- Pan, zoom (wheel), place pin, click-to-inspect, opacity, play/pause, frame stepping and two-frame comparison.
- Controls are labelled with text: **Observed**, **Historical Replay** and **Forecast**; replay never claims to be live.
- A **Live location · official alerts** toggle draws official alert geometry for the live place when the alert feed supplies polygons. It is off in historical replay.
- The basemap is an original vector sketch (state lines, towns, river, interstate shields); no third-party map tiles are bundled or cached.

### Storm Lab

- Real OpenGL 3.3 ray-marched volume of KTLX 20 May 2013 super-resolution reflectivity, built from decoded NEXRAD Level II archive scans.
- Camera orbit, overhead and side presets, altitude control, draggable vertical slice (drag the amber base line in the view or use the latitude slider), slice direction, and optional 2D view.
- Data inspector: value, quality classification, latitude/longitude, height km MSL, scan time, sweep/azimuth/range for measured gates, contributing scan, derivation text and units. The quality mask travels with the data; unknown space is blank, not clear air.
- **Data View** and **Cinematic View**. Cinematic View adds illustrative clouds and lighting; it is labelled on the control chip, the 3D overlay and the inspector, and never draws measured cloud outlines, lightning or hazard boundaries.
- **2D fallback** uses `QPainter` only: a vertical slice of the same data and masks, with click-to-inspect. Activate it with `--no-3d`, `MIST_NO_3D=1`, the “Use 2D fallback” button, or automatically if OpenGL 3.3 cannot start.
- Rendering and decoding run off the UI thread; volumes are decoded in background workers with a bounded LRU cache. Scrub changes cancel obsolete work.

### AI Weather Desk

- Deterministic code calculates; a local model may only rephrase. Without a model (the default), answers are generated from the calculation and sources.
- Separate **Ollama** (`http://127.0.0.1:11434`) and **LM Studio** (`http://127.0.0.1:1234/v1`) adapters. Both reject anything except literal loopback hosts (`127.0.0.1`, `localhost`, `::1`); cloud endpoints and lookalike hostnames are refused. There is no silent cloud fallback and no background model download.
- Provider/model selection, connection testing, timeouts and cancellation are in **Guide settings** (or **Model settings**). AI is off until you enable it; conversation history is not persisted.
- The model receives a small structured snapshot (place, timezone, units, forecast periods, current selection/frame/slice, freshness, source IDs) and has read-only tools: `get_forecast_periods`, `find_driest_two_hour_window`, `explain_radar_gap` and `inspect_radar_selection`. It has no shell, browsing, private-file access or write access.
- Every number-bearing model answer is validated against the snapshot and tool results. An invented number or citation, a wrong place/time, a timeout, or an unavailable model shows a deterministic answer with sources instead.
- Official warnings bypass AI. Questions about warnings surface the issuing authority's instructions and source link; the model cannot issue, upgrade, downgrade, suppress or retime an alert.

---

## Trust and data rules

- **Times:** stored in UTC (`Z`) and localized in the UI with the place's IANA timezone. Forecast periods and scans show local and UTC times where relevant.
- **Missing is not zero:** missing hourly rain chance, missing observation fields, blank radar voxels and missing scans are distinct from zero or clear air.
- **Alerts:** each alert carries issuing authority, affected area, issue/expiration times, status and original instructions. Updates, cancellations, replacements, expiration and alerts without geometry are handled. “No active alerts returned for this location as of [time]” is shown separately from “Alert feed unavailable” and from sample mode's “not checked”.
- **Staleness:** every record has source, product, place, units, valid/acquisition time and fetch time. Forecasts, observations and alerts age independently, with source-specific freshness rules and explicit stale/unavailable states. Live screens never silently switch to sample data. Sample, replay, cached and live modes are labeled in the top bar and in presentation view.
- **Network:** the only default network destinations are `api.weather.gov` for the selected place and, when you enable a local model, the loopback model server. There is no telemetry, analytics or account. Places, favorites, settings and cache stay local.
- **No warning authority:** MIST supplements official warning channels and does not replace them. It is not an official warning product and is not affiliated with or endorsed by NOAA or the NWS.

---

## Offline limits

- The bundled storm pack is **1.32 MB compressed** (about 4.0 MB decoded frame cache): four scans plus one explicit missing slot for a single station, region, product (reflectivity) and 26-minute window. It is not a general radar archive browser.
- Storm Lab and Radar Room in offline mode show only this pinned historical event. They do not download or display live radar, GOES satellite, radial velocity, dual-pol products, lightning, storm reports or hazard boundaries.
- The **2D fallback** shows the vertical slice only; it does not draw the 3D volume.
- The six built-in places (Denver, Seattle, Miami, New York, Moore) and the fictional sample city are the only selectors. Live radar for the current place is not implemented; Radar Room's live layer covers official alert geometry only.
- With no network and no cached weather for a new place, MIST shows an unavailable state for forecast, observation and alerts. It does not substitute sample data for live data.
- Cached weather shows its age and stale status. Alerts with no cached feed are reported as unavailable, never all-clear.
- Local AI is optional and never required. The installer does not install a model; without a running local server MIST uses deterministic answers.
- No third-party map tiles are used, so there is no tile-cache licensing limit. The basemap is a schematic vector sketch, not a surveyed map.

---

## Verified on this host

Full evidence, commands and per-gate results are in [`docs/VERIFICATION.md`](docs/VERIFICATION.md). Summary:

- **Tests:** 119 passed, 2 skipped in the offscreen suite (the skips are the opt-in live Ollama and real OpenGL checks). The real OpenGL check passes separately with `MIST_GL_TEST=1` on the host GPU (8/8 in `tests/test_render.py`). Live Ollama is verified separately with `MIST_TEST_OLLAMA=1` against a real local model.
- **Hardware actually present:** 2× **NVIDIA GeForce RTX 3050 6 GB**, driver 595.112.07 — **not** an RTX 5060 Ti. No split-GPU scheduling or pooled VRAM is implemented or claimed.
- **Measured GPU profile** (`profile/storm_profile_1080p.json`, 1920×989 viewport, OpenGL 3.3, frame KTLX-20130520-202058): time to first frame 17.7 ms widget / 28.9 ms wall; steady `paintGL` CPU time median 0.67 ms, p95 1.11 ms; mean interval 20.8 ms across an event-loop poll (not a pure frame rate). Peak VRAM is **not attributed** by `nvidia-smi` for this process and is reported as `null`.
- **Real captures:** eight screenshots at 1500×950 on the X11/xcb platform, including live Denver from `api.weather.gov`, the real OpenGL viewport on the RTX 3050, the 2D fallback, and presentation view. Regenerate with `QT_QPA_PLATFORM=xcb .venv/bin/python tools/capture_screenshots.py`.
- **Offline pack:** four real KTLX Level II scans plus one missing slot, SHA-256 pinned source objects, checksums verified, sampled values checked against an independent MetPy polar-gate reference fixture and inspected in measured, gridded and outside-coverage cases.
- **Installer:** tested in a temporary `HOME`; see `docs/VERIFICATION.md` for the exact install and launcher self-check output.
- **Not verified:** an RTX 5060 Ti, 4K rendering, peak VRAM attribution, a real LM Studio server (no server was running; its adapter is covered with HTTP fixtures), Windows/macOS, and a published release (none was made).

### Local AI setup (optional)

1. Start Ollama or LM Studio on loopback and load a model.
2. In MIST open **AI Desk → Guide settings · Ollama / LM Studio**, choose the provider, press **Refresh models**, select a model, tick **“Use a local model for explanation”**, press **Test**, then **Save**.
3. Environment overrides: `MIST_OLLAMA_URL` (default `http://127.0.0.1:11434`), `MIST_LMSTUDIO_URL` (default `http://127.0.0.1:1234/v1`). Non-loopback URLs are rejected.
4. Turn AI off at any time; deterministic answers and citations continue to work.

---

## Data sources and attribution

See [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) for full provenance, processing and reuse notes.

- **Forecast, observations and alerts:** U.S. National Weather Service API, `https://api.weather.gov` (forecast gridpoint hourly forecast, nearest-station latest observation, active alerts by point). These are U.S. Government works; MIST identifies itself with a `User-Agent` (`MIST_WEATHER_USER_AGENT` overrides it). MIST is not endorsed by NOAA or the NWS.
- **Radar archive:** NOAA NEXRAD Level II, station **KTLX**, 20 May 2013, scans 20:12:29, 20:20:58, 20:29:28 and 20:38:00 UTC. Source objects come from the Unidata public S3 mirror of the NOAA NEXRAD Level II archive: `https://unidata-nexrad-level2.s3.amazonaws.com/2013/05/20/KTLX/`. File IDs, byte sizes and SHA-256 checksums are recorded in `mist_weather/data/storm_pack/manifest.json` and `SHA256SUMS.json`.
- **NOAA attribution:** NOAA National Centers for Environmental Information (NCEI) and NOAA National Weather Service. NEXRAD Level II data are U.S. Government works in the public domain. MIST redistributes small derived reflectivity grids, not raw archive files, and is not an official warning product.
- **Decoder:** MetPy 1.7.1 `Level2File` was used only by `tools/build_storm_pack.py` to decode the raw archive scans into the pinned pack. MetPy is a development dependency of the pack builder, not a runtime dependency of the app.
- **Original work:** the MIST name, icon, theme, UI, vector basemap, renderer and deterministic analysis code are original to this project. No prior mockup branding, screenshots or assets are used; the earlier concept images were visual references only.
- **Dependencies:** PySide6 (LGPL-3.0), NumPy (BSD-3-Clause), Requests (Apache-2.0); development: pytest (MIT), MetPy (BSD-3-Clause). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## Project layout

```
mist-weather/
├── mist_weather/
│   ├── contracts.py          shared WeatherSnapshot, alerts, radar, provenance, cursor
│   ├── state.py              AppState, background workers, shared cursor/selection
│   ├── cli.py                mist-weather CLI (--check, --offline, --place, --no-3d, --smoke)
│   ├── providers/            NWS API client, places, SQLite cache, fixtures, sample city
│   ├── analysis/             dry-window ranking, alert lifecycle, snapshot builder
│   ├── radar/                StormPack reader, sampling, colormap
│   ├── render/               OpenGL 3.3 volume renderer + QPainter fallback
│   ├── ai/                   loopback-only Ollama/LM Studio adapters, tools, validation, desk
│   ├── ui/                   shell, Today, Radar Room, Storm Lab, AI pane, theme, widgets
│   ├── assets/               original MIST icon
│   └── data/                 storm pack, alert fixtures, sample-weather fixtures
├── tests/                    unit, trust, offscreen UI and opt-in GL/live tests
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

Not in v1: GOES satellite loops, radial velocity, additional radar products, live radar download, regional/global forecast providers, route weather, smoke/air-quality layers, narrated tours, model-vs-model comparison, flythrough export, and post-release planning aids (outdoor work, garden/frost, trip timing). These are intentionally deferred; the pinned storm and its provenance were completed first.

See [`docs/VERIFICATION.md`](docs/VERIFICATION.md) for what was tested, what was only fixture-tested, and what remains unverified.
