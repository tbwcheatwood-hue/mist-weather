# MIST verification record

Date of verification: **2026-12-19 (UTC)**. Project: `mist-weather` (version 0.1.0).
After verification, the source was installed for the local user and published to the public GitHub repository [tbwcheatwood-hue/mist-weather](https://github.com/tbwcheatwood-hue/mist-weather) at the user's request. No deploy, PyPI package or GitHub Release artifact was created.

## 1. Host actually used (measured)

| Item | Measured value |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic |
| CPU | AMD Ryzen 7 9800X3D 8-Core (16 threads) |
| GPU 0 | NVIDIA GeForce RTX 3050, 6144 MiB, driver 595.112.07 |
| GPU 1 | NVIDIA GeForce RTX 3050, 6144 MiB, driver 595.112.07 |
| OpenGL adapter seen by MIST | `NVIDIA GeForce RTX 3050/PCIe/SSE2`, `3.3.0 NVIDIA 595.112.07` |
| Python | 3.14.4 |
| Runtime packages | PySide6 6.12.1, NumPy 2.5.5, Requests 2.34.2 (installer venv); MetPy 1.7.1 in the dev venv for the pack builder |
| Qt platform used for GUI captures/GL | `xcb` (X11/XWayland), 1500×950 window; GL profile viewport 1920×989 |
| Local model servers | Ollama reachable at `127.0.0.1:11434`; LM Studio not running at `127.0.0.1:1234` |

**Hardware honesty:** the target RTX 5060 Ti 16 GB described in the brief was **not present**. This build was verified only on 2× RTX 3050 6 GB. No split-GPU scheduling, GPU numbering assumptions or pooled-VRAM behavior exists or is claimed. An RTX 5060 Ti, 4K rendering and VRAM attribution remain unverified.

## 2. Automated tests

```bash
cd mist-weather
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -rs
# 119 passed, 2 skipped in 4.79s
# skipped: tests/test_ai_trust.py:754 (real Ollama check is opt-in)
#          tests/test_render.py:188 (real GL check needs MIST_GL_TEST=1 + display)
```

New tests added for this delivery:

- `tests/test_dry_window.py` (9 tests): ranking by max/mean/earliest, gaps omitted and never zero, missing PoP, two-way ties, no complete window, during-afternoon exclusion of started windows, next-afternoon rollover, missing-afternoon state, UTC keys.
- `tests/test_radar_pack.py` (8 tests): pinned source keys/hashes, SHA256SUMS verification, correct 2013-05-20 scan times and station elevation, explicit missing slot and cursor stepping, mask/array consistency, independent reference sample tolerance, measured/gridded/outside inspection, composite sampling, bounded LRU cache and reference composites.
- `tests/test_state_ui.py` (6 tests): dry-window answer on the sample city highlights exactly two periods and citation jumps; place switch clears old snapshot/rows/answer immediately and falls to honest unavailable offline; gap explanation citation returns to the next scan in Storm Lab with the volume loaded and gap cleared; measured-gate inspector shows value/height/scan/source and missing step clears it; forced `--no-3d` fallback; presentation view hides controls and keeps mode/sources/timeline/inspector.

Existing suites cover provider parsing/caching/staleness/timezones, alert lifecycle, AI trust fixtures (invented numbers/citations, wrong place/time, timeouts, loopback-only URLs), Today/Radar Room UI, colormap and fallback.

### Opt-in real OpenGL test

```bash
QT_QPA_PLATFORM=xcb DISPLAY=:0 MIST_GL_TEST=1 .venv/bin/python -m pytest tests/test_render.py -q
# 8 passed
```

This runs the real `VolumeRenderWidget` on the host RTX 3050, including GL 3.3 context and volume upload.

### Opt-in real Ollama test

```bash
QT_QPA_PLATFORM=offscreen MIST_TEST_OLLAMA=1 \
  MIST_TEST_OLLAMA_MODEL='lms-mradermacher-deepseek-r1-distill-qwen-7b-spo-deepseek-v3-gguf-deeps-b9b970dd:latest' \
  .venv/bin/python -m pytest tests/test_ai_trust.py -k live -rs
# 1 passed, 31 deselected in 23.45s
```

This test talks to the real local Ollama server. It accepts either a validated model answer or a deterministic fallback with a stated reason, because both are valid trust outcomes. It confirms the live wire path, citation presence, the dry-window headline and the “not a guarantee” caveat. It does **not** claim the model's prose was accepted in this run. All invented-number/citation rejection paths are covered separately with fixture models. A real LM Studio server was not running; its adapter was tested only with fake HTTP responses.

## 3. GPU profile (measured, RTX 3050)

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

Notes from the profiler that apply here: `paintGL` time is CPU time inside paint including upload and overlay, while GPU completion is asynchronous; the wall interval includes the 1 ms event-loop poll and repaint scheduling, so it is **not** a measured FPS. Fallback was forced via `MIST_NO_3D=1` in tests and via the fallback path in capture 06; software rendering was never presented as GPU performance.

## 4. Real screenshots

`QT_QPA_PLATFORM=xcb .venv/bin/python tools/capture_screenshots.py` succeeded with “All capture checks passed.” Captures are 1500×950 PNGs in `screenshots/`:

1. `01-today-dry-window.png` — sample city, deterministic dry-window answer; 2:00–4:00 PM highlighted; 4 PM missing gap named.
2. `02-radar-room-replay.png` — KTLX 20:20:58 UTC scan, inspected composite 68.5 dBZ `measured_gate`.
3. `03-radar-room-gap-answer.png` — 20:16:43 UTC explicit gap with blank frame card and deterministic gap answer with two `select_scan` citations.
4. `04-storm-lab-data.png` — GPU Data View on the RTX 3050, 47.5 dBZ measured-gate inspector, GL overlay legend/compass/label composited from the live framebuffer.
5. `05-storm-lab-cinematic.png` — Cinematic View with “ILLUSTRATIVE CLOUDS — NOT MEASURED” in the overlay, chip and controls.
6. `06-storm-lab-fallback.png` — 2D QPainter fallback, vertically oriented correctly (low-level echo near 0–3 km, echo aloft to ~12 km), same subjectively checked 47.5 dBZ selection.
7. `07-live-denver-today.png` — live NWS Denver load in the capture run: `mode=LIVE forecast=fresh obs=fresh alerts=none` (no active alerts returned, not an all-clear; no alert polygons to display in this run).
8. `08-presentation-view.png` — presentation view over Storm Lab; top bar, AI pane, Storm Lab controls and timeline controls hidden; presentation bar, mode chips, data inspector and shared timeline visible.

The capture tool uses a temporary `MIST_HOME` and deletes it, so real user settings/cache were not modified. Citation-jump assertion printed: `citation jump -> workspace=storm, frame=KTLX-20130520-202058, ok=True`.

Screenshots were reviewed visually after the final fixes (timeline missing-label overlap removed; fallback orientation fixed; presentation controls hidden; GL overlay present in captures).

## 5. Offline pack and data checks

- Manifest: pack version 1, station KTLX, 4 present frames + 1 explicit missing slot (`KTLX-20130520-201643`), scan times all on 2013-05-20, site elevation 369 m.
- Source objects pinned by S3 key, byte count and SHA-256 for all five archive files (including the unbundled gap file), so the gap is documented rather than silently omitted.
- `SHA256SUMS.json` verifies every pack file in `tests/test_radar_pack.py`.
- `sample_volume()` checked for one measured gate, one gridded estimate (mean of neighbours, explicitly derived) and one outside-coverage voxel (blank, never zero); composite sampling also checked.
- Independent reference samples: pack grid value matches `grid_dbz` exactly; polar-domain `reference_dbz` agrees within 10 dBZ with at least one sample within 1 dBZ. High-gradient nearest-gate differences up to 9.5 dBZ are documented in `DATA_SOURCES.md`.
- Offline smoke check from the installed launcher: `MIST_smoke=ok place=sample-cedar-valley snapshot=yes alerts=sample cursor=0`.

## 6. User-level Linux installer check

Tested in a temporary HOME (`/tmp/mist-install-test-4c2B`), so the real user's desktop, menu, `~/.local/bin` and data directory were not touched by the test. The temporary files were removed after the check.

```bash
TMPHOME=$(mktemp -d)
HOME="$TMPHOME" XDG_DATA_HOME="$TMPHOME/.local/share" XDG_DESKTOP_DIR="$TMPHOME/Desktop" ./install-linux.sh
```

Observed (`rc=0`):

- Created a fresh venv and pip-installed PySide6 6.12.1, NumPy 2.5.5, Requests 2.34.2 and their dependencies from the network/pip cache.
- Installed code to `$TMPHOME/.local/share/mist-weather/app/`, venv to `.../venv/`, wrapper to `.../bin/mist-weather`, symlink in `$TMPHOME/.local/bin/mist-weather`, menu entry in `.../applications/mist-weather.desktop`, executable shortcut in `$TMPHOME/Desktop/mist-weather.desktop`, and icon in `.../icons/hicolor/scalable/apps/mist-weather.svg`.
- The launcher self-check reported: `storm pack: OK · 4 scans + 1 explicit gap · 1.32 MB · <TMPHOME>/.local/share/mist-weather/app/mist_weather/data/storm_pack` and `data directory: <TMPHOME>/.local/share/mist-weather`. The first test run exposed that Python's cwd `sys.path[0]` let the source checkout shadow the installed copy; the wrapper now runs from `$DATA_DIR` and the re-test used the installed pack.
- Installed smoke launch: `MIST_smoke=ok place=sample-cedar-valley snapshot=yes alerts=sample cursor=0`.
- `--uninstall` (`rc=0`): removed launcher, symlink, menu entry, Desktop shortcut, icon, app copy and venv; kept `mist.db` (settings/cache) and printed how to remove the data directory.

No `sudo` and no system-wide paths are used. No other application or project is touched.

## 7. Acceptance-gate summary

| Gate | Result | Evidence / limits |
| --- | --- | --- |
| Live basics: clean Linux launch | Pass | Offscreen and xcb launches; smoke and screenshots; live Denver load; installed launch smoke. |
| Location switching clears previous data | Pass | `test_switching_place_clears_previous_place_immediately`; state clears snapshot/alerts/highlights/answer before the worker runs. |
| Refresh, partial data, stale cache, outage | Pass (tests) | Provider/state tests cover freshness, stale, unavailable and partial feeds; live refresh exercised in captures. No destructive live outage simulation against `api.weather.gov` was performed. |
| Timezone / DST | Pass (tests) | Provider and dry-window tests use `America/Denver` and UTC conversions; sample fixture local dates show MDT. |
| 2D fallback without GPU | Pass | Forced fallback tests, installed `--no-3d`/`MIST_NO_3D=1`, screenshot 06; official alerts, Today and Radar Room do not depend on OpenGL. |
| Alerts: active/updated/cancelled/expired/no-alert/feed-unavailable/no-geometry | Pass (fixtures) | `tests/test_alerts.py` covers lifecycle and feed states; sample card shows “not checked”; live Denver returned no active alerts and displayed “none” without claiming all-clear. Real live alert polygons were not active during testing, so alert geometry drawing was not seen with live data. |
| Alerts work with AI disabled | Pass | AI is off by default; sample and live screenshots show alerts with AI off; deterministic answers work without a model. |
| Replay never shows historical alerts as current | Pass (tests/UI) | Replay alerts are not current; Radar Room requires the live alert toggle; archived alerts excluded. |
| Real archive replay, known values, missing frame | Pass | Pack checksums/manifest, independent reference samples, measured/gridded/outside inspections, missing-slot cursor tests and screenshots. |
| AI trust: dry-window, highlight, source, missing hours/ties | Pass | `test_dry_window.py`, `test_ai_trust.py`, UI test; deterministic answer printed in capture. |
| AI trust: invented number/citation fallback | Pass (fixtures) | Fake adapter tests reject invalid numbers/citations/place/time/timeouts and return deterministic answers. |
| Both AI providers tested with fixtures | Pass | Ollama and LM Studio fake HTTP tests; loopback-only enforcement tested for both. |
| Real local model | Partial | Real Ollama opt-in test passed; real LM Studio not run (server not running). |
| Performance on actual GPU | Pass with stated limits | RTX 3050 profile recorded; VRAM null; RTX 5060 Ti and 4K not tested; no FPS claim. |
| Ship artifacts: source, tests, pack, launcher, shortcut, screenshots, README | Pass | All present in the repository; installer verified in temp HOME and then used for the real local install; README documents install, attribution, offline limits and verified list. |
| Publish / deploy / commit | **Published on request; not deployed** | Public GitHub repository created and source pushed after the user asked to publish. No GitHub Release, PyPI package or hosted deploy; the app was installed locally with the user-level installer. |

## 8. Known unverified or limited items

- RTX 5060 Ti 16 GB, 4K viewport, GPU split scheduling, device-ID selection across mixed cards and peak VRAM attribution.
- Real LM Studio server; only HTTP-fixture tests.
- Live alert polygon geometry; no active alert was returned during the test window.
- Live radar download/loop, GOES, radial velocity, additional products, global providers, planning aids and other post-v1 features are intentionally absent.
- Map is a schematic vector basemap, not a tile-based geographic basemap.
- Full end-to-end GUI automation beyond the offscreen pytest window checks and the capture-script assertions; no manual click-through of every control was recorded.
