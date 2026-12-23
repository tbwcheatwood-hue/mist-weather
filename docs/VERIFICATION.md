# MIST verification record

Date of verification: **2026-12-19 (UTC)**. Project: `mist-weather` (source on `main`).
The source is published to the public GitHub repository [tbwcheatwood-hue/mist-weather](https://github.com/tbwcheatwood-hue/mist-weather). No deploy, PyPI package or GitHub Release artifact was created.

## 1. Host actually used (measured)

| Item | Measured value |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic |
| CPU | AMD Ryzen 9800X3D 8-Core (16 threads) |
| GPU 0 | NVIDIA GeForce RTX 3050, 6144 MiB, driver 595.112.07 |
| GPU 1 | NVIDIA GeForce RTX 3050, 6144 MiB, driver 595.112.07 |
| OpenGL adapter seen by MIST | `NVIDIA GeForce RTX 3050/PCIe/SSE2`, `3.3.0 NVIDIA 595.112.07` |
| Python | 3.14.4 |
| Runtime packages | PySide6 6.12.1, NumPy 2.5.5, Requests 2.34.2 (installer venv); MetPy 1.7.1 in the dev venv for the pack builder |
| Qt platform used for GUI captures/GL | `xcb` (X11/XWayland), 1500×950 window; GL profile viewport 1920×989 |
| Local model servers | Ollama reachable at `127.0.0.1:11434`; LM Studio not running at `127.0.0.1:1234` |

**Hardware honesty:** the target RTX 5060 Ti 16 GB described in the original brief was **not present**. This build was verified only on 2× RTX 3050 6 GB. No split-GPU scheduling, GPU numbering assumptions or pooled-VRAM behavior exists or is claimed. An RTX 5060 Ti, 4K rendering and VRAM attribution remain unverified.

## 2. Automated tests and static checks

```bash
cd mist-weather
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -rs
# 214 passed, 2 skipped in 14.18s
# skipped: tests/test_ai_trust.py:777 (real Ollama check is opt-in)
#          tests/test_render.py:226 (real GL check needs MIST_GL_TEST=1 + display)
```

- The same suite passes with `-W error::ResourceWarning`.
- `python -m compileall -q mist_weather tests` exits 0.
- `ruff` is not installed in `.venv`, so no Ruff run was made. No bare `except:` blocks remain in the package.
- Real GL: `QT_QPA_PLATFORM=xcb DISPLAY=:0 MIST_GL_TEST=1 .venv/bin/python -m pytest tests/test_render.py -q` → **12 passed**.

Test file coverage (213 top-level test functions; one parametrized test adds one case):

- `tests/test_providers.py` (50) — NWS parsing, freshness, caching, partial/outage, timezone/DST, Open-Meteo enrichment and forecast fallback, NWS alert preservation, geocoding/retry paths, config atomic writes/corrupt backup/string booleans, cache corruption recovery, HTTP cache eviction, state LIVE boot, location CRUD/search, alert notification policy, stale-result cancellation.
- `tests/test_alerts.py` (18) — alert lifecycle normalization, no-geometry alerts, replay never current, cached stale feeds, lifecycle diffing for new/updated/upgraded/cancelled alerts.
- `tests/test_dry_window.py` (14) — ranking, gaps omitted and never zero, missing PoP, ties, afternoon rollover, no-PoP fallback, custom presets with limits/rejections/missing wind and temperature, honest no-matching-window output.
- `tests/test_radar_pack.py` (15) — pinned source keys/hashes, SHA256SUMS verification, scan times/station elevation, missing slot/cursor stepping, masks, independent reference samples, measured/gridded/outside inspection, bounded LRU cache, live decoder/XML safety.
- `tests/test_radar_room.py` (14) — replay/live alert/live radar layers, stale tile guards, projection/hit tests, timer/playback cleanup, tile cache bounds.
- `tests/test_render.py` (12) — colormap, fallback, slice geometry, GL resource cleanup, malformed radial safeguards and opt-in real GL context check.
- `tests/test_ai_trust.py` (50) — dry-window answers, citations, invented numbers/citations fallback, wrong place/time, timeouts, loopback/private-LAN/Tailscale/mDNS endpoint validation, malformed URLs, stream parsing/cancellation, duplicate chunk rejection, read-only tool schema validation, prompt compaction, safe markdown, UI quick actions/settings/streaming; opt-in real Ollama test.
- `tests/test_today_ui.py` (19) and `tests/test_state_ui.py` (18) — Today charts/cards/presets/units, shell/settings/locations/tray/polling, worker callbacks on the main thread, dry-window highlights/citations, place-switch clearing, gap citation jump, measured-gate inspector, missing-slot clearing, forced fallback, presentation view.

### Opt-in real Ollama test

```bash
QT_QPA_PLATFORM=offscreen MIST_TEST_OLLAMA=1 \
  MIST_TEST_OLLAMA_MODEL='<loaded model>' \
  .venv/bin/python -m pytest tests/test_ai_trust.py -k live -rs
```

This test talks to the real local Ollama server. It accepts either a validated model answer or a deterministic fallback with a stated reason, because both are valid trust outcomes. It confirms the live wire path, citation presence, dry-window headline and the “not a guarantee” caveat; it does not claim model prose was accepted. All invented-number/citation rejection paths are covered separately with fixture models. A real LM Studio server was not running; its adapter is covered with fake HTTP/stream responses.

## 3. Audit hardening summary

A full-spectrum audit used four parallel isolated worktrees (data/state/cache, radar/render, UI/threading/packaging, AI/security) followed by a final hardening pass (commit `a0d9f11`). Confirmed defects fixed and covered by tests:

- Worker callbacks routed through queued `AppState` signals to the GUI thread; stale weather/radar/alert/AI results discarded with tokens; late AI chunks suppressed after cancel.
- SQLite connections closed on all paths; corrupt cache/config backup and rebuild; bounded HTTP cache and tile caches; safe config boolean parsing; bounded geocoding retries.
- Fixture places cannot load in LIVE; stale live radar cleared on place/mode changes.
- Live tile and Storm Lab volume requests discard stale results; playback/timers stop on hide/close; live NEXRAD rejects DTD/entity XML, handles date rollover and malformed radials; GL programs/VAOs/textures are released with a current context.
- AI adapters close streams on cancel and reject malformed/incomplete/multi-line SSE/NDJSON; tool arguments are schema-validated with bounded loops; prompt snapshots are compacted; endpoint validation rejects public/malformed URLs; markdown rendering escapes HTML and blocks unsafe links.
- UI location search is generation-filtered and delivered on the GUI thread; saved units apply across Today/charts; polling restarts after tray restore/mode change; stale scroll timers and empty timeline keys are guarded; fallback persistence and CLI `--home` ordering fixed; smoke mode closes cleanly.

## 4. GPU profile (measured, RTX 3050)

Source: `profile/storm_profile_1080p.json`, produced by:

```bash
QT_QPA_PLATFORM=xcb DISPLAY=:0 .venv/bin/python tools/profile_storm.py \
  --frames 30 --width 1920 --height 1080 --json profile/storm_profile_1080p.json
```

| Metric | Value |
| --- | --- |
| Adapter / GL version | NVIDIA GeForce RTX 3050/PCIe/SSE2 · 3.3.0 NVIDIA 595.112.07 |
| Logical viewport | 1920×989 (DPR 1.0), frame `KTLX-20130520-202058` |
| Time to first frame | 17.729 ms (inside widget from `set_volume`), 28.888 ms (profiler wall) |
| `paintGL` CPU time (steady, 30 frames) | min 0.496 ms, median 0.674 ms, p95 1.110 ms, max 1.171 ms, mean 0.766 ms |
| Wall interval between paints | min 1.8 ms, median 16.316 ms, p95 51.524 ms, mean 20.799 ms |
| Peak VRAM | **null** — `nvidia-smi` does not attribute this process's graphics memory; no number is claimed |
| Pack bytes | 1,317,792 compressed on disk (1,341,026 with directory metadata) |
| Loaded frame cache | 3,985,344 bytes |
| Packed texture source | 1,054,944 bytes |

Notes from the profiler: `paintGL` time is CPU time inside paint including upload and overlay, while GPU completion is asynchronous; the wall interval includes the 1 ms event-loop poll and repaint scheduling, so it is **not** a measured FPS. Fallback was forced via `MIST_NO_3D=1` in tests and via the fallback path in capture 06; software rendering was never presented as GPU performance.

## 5. Real screenshots (refreshed after live upgrade)

`QT_QPA_PLATFORM=xcb DISPLAY=:0 .venv/bin/python tools/capture_screenshots.py` exited 0 with “All capture checks passed.” Captures are 1500×950 PNGs in `screenshots/`, refreshed for the current UI:

1. `01-today-dry-window.png` — sample/replay city, deterministic dry-window answer with the active Yard / Mowing preset; 2:00–4:00 PM highlighted; 4 PM missing gap named.
2. `02-radar-room-replay.png` — KTLX 20:20:58 UTC scan, inspected composite 68.5 dBZ `measured_gate`.
3. `03-radar-room-gap-answer.png` — 20:16:43 UTC explicit gap with blank frame card and deterministic gap answer with scan citations.
4. `04-storm-lab-data.png` — GPU Data View on the RTX 3050, 47.5 dBZ measured-gate inspector, GL overlay legend/compass/label composited from the live framebuffer.
5. `05-storm-lab-cinematic.png` — Cinematic View with “ILLUSTRATIVE CLOUDS — NOT MEASURED” in the overlay, chip and controls.
6. `06-storm-lab-fallback.png` — 2D QPainter fallback, vertically oriented correctly, same selection as the 3D view.
7. `07-live-denver-today.png` — live Denver load in the capture run: `mode=LIVE forecast=fresh obs=fresh alerts=none` (no active alerts returned, not an all-clear).
8. `08-presentation-view.png` — presentation view over Storm Lab; top bar, AI pane, Storm Lab controls and timeline controls hidden; presentation bar, mode chips, data inspector and shared timeline visible.

The capture tool uses a temporary `MIST_HOME` and deletes it, so real user settings/cache were not modified. Citation-jump assertion printed: `citation jump -> workspace=storm, frame=KTLX-20130520-202058, ok=True`.

## 6. Headless, packaging and live smoke checks

### Headless / CLI

- `.venv/bin/python -m mist_weather --help` exits 0.
- Offscreen `MainWindow` instantiate → process events → close exits cleanly with no traceback.
- `QT_QPA_PLATFORM=offscreen MIST_DISABLE_POLLING=1 ./run.sh --demo --offline --smoke` prints `MIST_smoke=ok place=sample-cedar-valley snapshot=yes alerts=sample cursor=0` and exits 0.
- `.venv/bin/python -m mist_weather --demo --offline --smoke` behaves the same; `--offline`, `--location`, `--minimized`, `--no-3d`, `--home` and `--replay` were exercised in CLI/UI tests and smoke runs.
- Fresh temporary home boots Denver, CO in LIVE mode with no sample data loaded.

### Temporary-HOME installer check

Tested with temporary `HOME`, `XDG_DATA_HOME`, `XDG_CONFIG_HOME`, `XDG_CACHE_HOME` and `XDG_DESKTOP_DIR`, so the real user's desktop/menu/data were untouched:

- `packaging/install-linux.sh` installed code, venv, wrapper, symlink, menu entry, icon and Desktop shortcut.
- Installed launcher `--check` passed and reported the installed `mist_weather` package and storm pack from its own data directory.
- Installed launcher `--demo --offline --smoke` exited 0 with `MIST_smoke=ok`.
- `--uninstall` removed launcher, symlink, menu entry, shortcut, icon, app copy and venv while keeping runtime data/settings.

No `sudo` and no system-wide paths are used. No other application or project is touched.

### Live smoke (ZIP 30132, network available)

Headless Python smoke on 2026-12-19 (UTC):

- Geocoding resolved ZIP `30132` to **Dallas, GA** (33.9163, −84.8278, `America/New_York`).
- Nearest radar sites: **KFFC** (66 km SE), KHTX, KJGX.
- NWS + Open-Meteo snapshot merge returned **156 hourly**, **14 daily** periods, `forecast=fresh`, `obs=fresh`, alerts state `none`, and present supplemental metrics (US AQI, PM2.5, ozone, UV, sunrise/sunset, precipitation).
- Live NEXRAD S3 listing resolved the latest key `2026/12/19/KFFC/KFFC20261219_161904_V06`; a live KFFC Level II volume decoded successfully (VCP 35, 28×96×96 grid, observed dBZ values).
- IEM TMS/WMS live radar tiles and frames are exercised through the upgraded provider tests; the old third-party tile index is no longer used.

### Capture warning note

The xcb screenshot capture exited 0 after all eight captures. Qt printed `QOpenGLTexturePrivate::destroy() called without a current context` warnings at process teardown, after capture checks completed. This does not affect the screenshots or normal window close, but is recorded as a known teardown warning.

## 6.1 v0.3.0 upgrade verification (radar, overlays, AI and MCP)

This section records the upgrade pass: Unidata archive and real-time chunks, IEM/MRMS, GOES-19/GLM, dual-pol Radar Room with synchronized split pane and RHI slicer, live 3D pipeline, SPC/SBW overlays and dispatch, grounded AI tools and the opt-in read-only MCP server.

- Offscreen suite: run with `QT_QPA_PLATFORM=offscreen MIST_DISABLE_POLLING=1 .venv/bin/python -m pytest -q` (see section 2 for the latest count and skips).
- AI trust suite plus new MCP/tool tests: `tests/test_ai_trust.py` (50 passed, 1 opt-in skip) and `tests/test_ai_mcp_upgrade.py` (14 passed) on 2026-12-23 UTC.
- Real GL render check: `QT_QPA_PLATFORM=xcb DISPLAY=:0 MIST_GL_TEST=1 .venv/bin/python -m pytest tests/test_render.py -q` (see section 2).
- `python tools/verify_alerts.py` validates live NWS alert geometry and warning tag parsing.
- `python tools/profile_storm.py` writes the 1080p profile compared with `profile/storm_profile_1080p.json`; no VRAM or FPS claim is made when the tool cannot measure it.
- MCP server remains off by default. `python -m mist_weather --help` lists `--mcp` and `--mcp-http`; the HTTP mode refuses non-loopback hosts. The standalone server reports unavailable radar/stale data explicitly rather than inventing values.
- Network-dependent upgrades (MRMS GRIB2, GOES-19 ABI/GLM, live Unidata chunk streaming, SPC/AFD live endpoints) are covered by mocked fixtures plus explicit unavailable-path tests; a live network run was not repeated for every new endpoint.

## 7. Acceptance-gate summary

| Gate | Result | Evidence / limits |
| --- | --- | --- |
| Live basics: clean Linux launch | Pass | Offscreen and xcb launches; smoke; refreshed screenshots; live Denver; installed launch smoke. |
| Location switching clears previous data and stays in sync | Pass | State tests: snapshot/alerts/highlights/answer/live volume cleared before worker runs; sample forces REPLAY. UI test: header and Today/Radar Room/Storm Lab switchers all follow one change, and nearest radar sites update while offline. |
| Saved locations and geocoding | Pass | Provider/state/UI tests with mocked geocoding; live ZIP 30132 smoke; stale search response suppression. |
| Refresh, partial data, stale cache, outage | Pass (tests) | Provider/state tests cover freshness, stale, unavailable, partial feeds, Open-Meteo fallback with NWS alerts preserved; live refresh exercised in captures/smoke. No destructive live outage simulation against `api.weather.gov`. |
| Timezone / DST | Pass (tests) | Provider and dry-window tests use `America/Denver` and UTC conversions. |
| 2D fallback without GPU | Pass | Forced fallback tests, installed `--no-3d`/`MIST_NO_3D=1`, screenshot 06; official alerts, Today and Radar Room do not depend on OpenGL. |
| Real GL rendering and cleanup | Pass | Opt-in GL test 12 passed on RTX 3050; GL cleanup tests; screenshot 04. |
| Alerts: active/updated/upgraded/cancelled/expired/no-alert/feed-unavailable/no-geometry | Pass (fixtures) | `tests/test_alerts.py` and notification tests; sample card shows “not checked”; live Denver/30132 returned no active alerts and displayed “none” without claiming all-clear. Real live alert polygons were not active during testing; geometry drawing is covered by fixture/UI tests. |
| Alerts work with AI disabled; replay never current | Pass | AI off by default; replay alerts excluded from current; Radar Room live layer only for current alerts. |
| Live radar tiles and basemap | Pass (fixtures/live smoke) | IEM TMS/WMS frames, optional MRMS S3 ingestion, tile cache bounds, Web Mercator, compare/layers/timers, offline layer switch and location recenter covered by tests; Esri World Dark Gray basemap tiles return map images with OSM fallback. |
| Live NEXRAD volume decode | Pass | ZIP 30132 smoke fetched/decoded KFFC VCP 35; decoder/XML/radial safety covered by tests. |
| Historical archive replay, known values, missing frame | Pass | Pack checksums/manifest, independent reference samples, measured/gridded/outside inspections, missing-slot cursor tests and screenshots. |
| AI trust: dry-window, presets, highlight, source, missing hours/ties | Pass | `test_dry_window.py`, `test_ai_trust.py`, UI tests; deterministic answer printed in capture. |
| AI trust: invented number/citation fallback, streaming, cancellation, security | Pass (fixtures) | Fake adapter tests reject invalid numbers/citations/place/time/timeouts/malformed streams; endpoint validation, tool schema bounds, prompt compaction, markdown escaping and stale chunk tests pass. |
| Both local AI providers tested with fixtures | Pass | Ollama and LM Studio/OpenAI-compatible fake HTTP tests; private LAN/Tailscale acceptance and public host rejection tested. |
| Real local model | Partial | Real Ollama opt-in path verified earlier (streaming + validation/fallback); real LM Studio not run. |
| Performance on actual GPU | Pass with stated limits | RTX 3050 profile recorded; VRAM null; RTX 5060 Ti and 4K not tested; no FPS claim. |
| Ship artifacts: source, tests, pack, launcher, shortcut, fresh screenshots, README/docs | Pass | All present in the repository; installer verified in temp HOME and used for the local user install; docs updated for the live upgrade. |
| Publish / deploy / commit | **Published on request; not deployed** | Public GitHub repository updated after the user asked to push. No GitHub Release, PyPI package or hosted deploy. |

## 8. Known unverified or limited items

- RTX 5060 Ti 16 GB, 4K viewport, GPU split scheduling, device-ID selection across mixed cards and peak VRAM attribution.
- Real LM Studio / llama-server / vLLM servers; only Ollama live was exercised, with HTTP fixtures for other adapters.
- Live alert polygon geometry; no active alert was returned during the test window, so it is fixture/UI-tested only.
- Live NEXRAD now decodes dual-pol products (reflectivity, base/storm-relative velocity with Nyquist dealiasing, CC, ZDR, KDP, echo top, VIL, hydrometeor class) and real-time chunks; optional MRMS GRIB2 decoding requires an external decoder library and degrades to unavailable when absent. Corrupt/empty/unsupported frames are rejected explicitly.
- Live basemap/radar tiles require network or cached tiles; third-party tile availability and terms are outside MIST's control.
- Full end-to-end GUI automation beyond offscreen pytest window checks, smoke runs and capture-script assertions; no manual click-through of every control was recorded.
- Capture process teardown prints Qt texture-destroy warnings on xcb as noted above.
