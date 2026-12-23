# Data sources, provenance and rights

This document records where MIST's data comes from, how it is transformed, what crosses the network, and what rights apply. All services listed for weather, geocoding and radar are keyless; none require an API key, account or subscription. MIST sends no telemetry or analytics.

## 1. Live weather — National Weather Service API and Open-Meteo

### 1.1 NWS (primary weather, observations and official alerts)

Base URL: `https://api.weather.gov` (see `mist_weather/providers/nws.py`).

Requests are made only for the selected place:

| Purpose | Endpoint (after `/points/{lat},{lon}` lookup) | Notes |
| --- | --- | --- |
| Hourly forecast | the `forecastHourly` URL returned by `/points`, normally `/gridpoints/{wfo}/{x},{y}/forecast/hourly` | primary forecast source |
| Daily forecast | the `forecast` URL returned by `/points`, normally `/gridpoints/{wfo}/{x},{y}/forecast` | primary forecast source |
| Latest observation | `/stations/{stationId}/observations/latest` for the nearest station returned by `/points`, with observation-stations fallback | primary current conditions |
| Alerts | `/alerts/active?point={lat},{lon}` | only official alert source; never overwritten by Open-Meteo |

- **Identification:** requests send a `User-Agent`. The default identifies MIST as a local weather workstation. Set `MIST_WEATHER_USER_AGENT` to identify your own deployment; NWS asks clients to identify themselves and provide contact information.
- **Timeouts and retries:** bounded connect/read timeouts, bounded retries with backoff and a capped `Retry-After`; failed requests become explicit unavailable states, not empty results.
- **Records:** forecast periods, observations and alerts each carry a stable source ID or URL, source, product type, place, units, valid/observation time, fetch time and provenance. All times are stored in UTC (`Z`) and localized only in the UI.
- **Units:** NWS values are normalized into MIST units (temperature °F, wind mph, pressure inHg where supplied, visibility miles, etc.) with the original unit recorded. Fields the provider does not supply stay `None`; MIST does not substitute zero. “Feels like” and dew point are shown only when provided (or clearly marked derived where applicable). The NWS observation used in testing did not report a condition string; MIST displayed “Condition not reported” rather than inventing one.
- **Caching:** SQLite metadata and cached response bodies live under the MIST data directory (`MIST_HOME`, default `~/.local/share/mist-weather`; cache root under the data dir or `~/.cache/mist-weather`). Freshness is tracked separately for forecasts, observations and alerts. Stale cache is shown with its age. Live mode never silently falls back to sample data. The HTTP cache is bounded by entry count and bytes; ETag/304 revalidation is supported.
- **Alerts:** statuses include active, updated, upgraded, cancelled, expired, no active alerts returned, and feed unavailable. An alert without geometry is still listed with its text, authority, area and times. “No active alerts returned” is distinct from “feed unavailable”, and neither is shown as an all-clear when the feed is unavailable or when the place is the fictional sample city (`sample · not checked`).
- **Storm-based warning tags:** MIST parses NWS `parameters` tags for `TORNADO=OBSERVED/RADAR INDICATED/POSSIBLE`, `HAIL>=2.00"`, `WIND>=70 mph`, `PDS`, `TORNADO EMERGENCY` and `FLASH FLOOD EMERGENCY` into `WarningSeverityTag` records used for visual escalation, notification priority and AI grounding. Missing tags are not guessed.
- **Area Forecast Discussion (AFD):** the nearest WFO AFD is fetched from the NWS API products endpoint, cached with ETag/stale handling, and exposed as a bounded excerpt in Today, the AI tools (`get_afd_excerpt`) and the MCP summary tool.
- **Rights:** NWS information is a U.S. Government work and is in the public domain in the United States. MIST is not affiliated with or endorsed by NOAA or the National Weather Service. NWS data is advisory; official warnings remain the authority.

### 1.1.1 SPC severe-weather overlays and Local Storm Reports

- **Source:** NOAA Storm Prediction Center public GeoJSON services on spc.noaa.gov, fetched and cached by `mist_weather/providers/spc.py`: Day 1-3 Convective Outlook polygons (Categorical plus Tornado/Wind/Hail probabilistic), Mesoscale Discussions (with polygons where supplied), watch polygons (from SPC/NWS) and Local Storm Reports (tornado, hail, wind).
- **Use:** map layers and click inspection in Radar Room, severe badges in Today and the top bar, watch-list intersection checks in proactive notification rules, AI/MCP summaries and weekly severe summaries. Missing or failed layers show as unavailable rather than empty clear weather.
- **Rights:** NOAA SPC products are U.S. Government works in the public domain. MIST is not an official warning product.

### 1.2 Open-Meteo (enrichment and forecast fallback)

Endpoints (keyless, see `mist_weather/providers/open_meteo.py`):

- Forecast: `https://api.open-meteo.com/v1/forecast`
- Air quality: `https://air-quality-api.open-meteo.com/v1/air-quality`

MIST uses Open-Meteo in two ways:

1. **Enrichment** for a live NWS snapshot: UV index maximum, sunrise, sunset, daylight duration, daily precipitation totals (24 h and 48 h), and air quality (US AQI, PM2.5, ozone). These appear in Today's Environment card with source line `Enrichment: Open-Meteo (air quality, UV, sun times, precipitation)` and are attached as optional `SupplementalMetrics` with their own fetch time/stale flag.
2. **Forecast fallback** when NWS gridpoints fail or return no hourly/daily data, or for places outside NWS coverage. Open-Meteo supplies current conditions, hourly and daily periods, with explicit provenance. Alerts stay on the NWS alert feed: an Open-Meteo fallback never invents or clears official alerts, and when alerts are unavailable they are shown as unavailable. Fallback status is written into the forecast feed detail.

Open-Meteo data are requested with `timezone=auto`, Fahrenheit/mph/inch units matching MIST's canonical units, and cached with stale fallback. Failure is explicit and never substituted with sample data.

- **Attribution and terms:** Open-Meteo (open-meteo.com), free keyless weather and air-quality API, CC BY 4.0 attribution. MIST shows the attribution in the Environment card and README; review upstream terms if you redistribute MIST as a service.

### 1.3 Geocoding and place lookup

Location search in the Locations dialog or via `--location` accepts a US ZIP code, `"City, ST"` (or city/country text) or `"lat, lon"`:

- **Open-Meteo geocoding:** `https://geocoding-api.open-meteo.com/v1/search` for city/state names.
- **Zippopotam.us:** `https://api.zippopotam.us/us/{zip}` for US ZIP codes.
- **Nominatim (OpenStreetMap):** `https://nominatim.openstreetmap.org/search` and `/reverse` as fallback, with a MIST `User-Agent`.
- Results are cached in SQLite; geocoding retries transient HTTP/network failures with a bounded retry policy.
- **Rights/attribution:** Open-Meteo geocoding (CC BY 4.0 as above); Zippopotam.us public API; OpenStreetMap data © OpenStreetMap contributors, available under the Open Database License (ODbL) — attribution shown where Nominatim data is used.

## 2. Historical storm archive — NOAA NEXRAD Level II (KTLX, 20 May 2013)

### 2.1 Source objects

All raw scans are from station **KTLX** (Oklahoma City / Twin Lakes, OK; site elevation 369 m) on **20 May 2013**, product V06 super-resolution reflectivity, fetched from the Unidata public S3 mirror of the NOAA NEXRAD Level II archive:

Prefix: `https://unidata-nexrad-level2.s3.amazonaws.com/2013/05/20/KTLX/`

| Frame ID | UTC scan time | Source key | Bundled? |
| --- | --- | --- | --- |
| `KTLX-20130520-201229` | 2013-05-20 20:12:29 | `KTLX20130520_201229_V06.gz` | yes |
| `KTLX-20130520-201643` | 2013-05-20 20:16:43 | `KTLX20130520_201643_V06.gz` | **no — explicit missing slot** |
| `KTLX-20130520-202058` | 2013-05-20 20:20:58 | `KTLX20130520_202058_V06.gz` | yes |
| `KTLX-20130520-202928` | 2013-05-20 20:29:28 | `KTLX20130520_202928_V06.gz` | yes |
| `KTLX-20130520-203800` | 2013-05-20 20:38:00 | `KTLX20130520_203800_V06.gz` | yes |

Each source object's URL, byte size and SHA-256 are recorded in `mist_weather/data/storm_pack/manifest.json` (`source_objects`). `SHA256SUMS.json` hashes every bundled pack file. The raw archive files are not redistributed; only compact derived grids are bundled.

### 2.2 Pack summary

- Files: `mist_weather/data/storm_pack/frame_*.npz` (4), `manifest.json`, `SHA256SUMS.json`.
- Compressed pack size: 1,317,792 bytes (about 1.32 MB); on-disk with manifest: about 1.34 MB.
- Grid: `nz=36, ny=99, nx=74`; lat 35.12–35.56 °N, lon −97.68 to −97.28 °W, height 0.5–18.0 km MSL, 0.5 km spacing east/north/vertical.
- The missing slot is explicit in the manifest and in the shared cursor. `KTLX20130520_201643_V06.gz` exists upstream, but it is not bundled. MIST displays no observation for that slot, does not smooth, copy or interpolate a neighbour into it, and never treats unknown space as clear air.
- The four present frames' composite maxima are 68.5, 68.5, 70.5 and 68.0 dBZ (order: 20:12:29, 20:20:58, 20:29:28, 20:38:00 UTC).

### 2.3 Processing pipeline (`tools/build_storm_pack.py`)

1. Decode each archive scan with the tested **MetPy 1.7.1** `Level2File` decoder. MetPy is a build-time/dev dependency only; it is not needed to run MIST.
2. Read each radial gate's reflectivity, azimuth, range, sweep elevation and timestamp. Preserve station position, site elevation, sweep angles and range-gate geometry in the frame metadata.
3. Convert gate (azimuth, slant range) to an east/north position relative to KTLX and a beam-centre height with the standard **4/3-Earth refraction** beam-height model, adding the KTLX site elevation (height datum: km above mean sea level).
4. Place each gate on the nearest 0.5 km east/north/height voxel. If multiple gates fall in one voxel, the nearest gate wins (only that gate's value and metadata are stored).
5. **Quality masks travel with the data.** Codes: `0 = outside coverage / no data`, `1 = measured at a radar gate`, `2 = estimated by gridding`. Face-adjacent voxels with at least two measured neighbours are filled with their mean and explicitly marked estimated. All other empty voxels stay missing (`NaN` + quality 0).
6. Build the column-maximum composite and its quality code for maps. Composite equals the strongest mapped voxel in the column and keeps its quality.
7. Record scans, missing slot, source object hashes, processing text and independent reference samples in the manifest. No interpolation is performed across time slots.

Assumptions and limits:

- Standard refraction only; no terrain blocking, partial beam blockage correction or attenuation correction.
- Gate splatting is nearest-neighbour onto a 0.5 km grid; it does not reconstruct sub-grid structure. Display interpolation in the renderer is visual only; the inspector reports the nearest voxel's real quality and derivation.
- Reflectivity only; radial velocity is excluded because sign conventions, aliasing and a single-radar wind field are not validated here.
- The pack is a derived research/education replay, not an official warning product and not the raw archive.

### 2.4 Independent reference samples

`manifest.json` → `reference_samples` holds six locations with both the gridded voxel value (`grid_dbz`, nearest-gate splat used by MIST) and an independent polar-domain reference (`reference_dbz`, nearest gate to the voxel centre via a direct Level II `Level2File` lookup). Tests require:

- the pack's `sample_volume()` value equals `grid_dbz` (within 0.02 dBZ), and
- the gridded and polar-reference values agree within **10 dBZ**, with at least one sample within 1 dBZ.

The tolerance is documented rather than hidden: the two lookups use different nearest-neighbour sampling conventions and can select adjacent gates near a tight reflectivity gradient. High-gradient samples differ by up to 9.5 dBZ. They are suitable for checking the pack builder and detector against an independent decoder, not for calibration-grade comparisons. `sample_volume()` reports the actual stored gate's sweep, azimuth, range and derivation, not the polar reference's.

### 2.5 Attribution and rights

> NOAA National Centers for Environmental Information (NCEI) and NOAA National Weather Service. NEXRAD Level II data are U.S. Government works in the public domain. This compact pack redistributes derived reflectivity grids, not raw archive files, and is not an official warning product.

Attribution is also shown in the Radar Room footer, Storm Lab offline-pack card, and manifest.

## 3. Live radar and basemap

### 3.1 Live 2D radar tiles — Iowa Environmental Mesonet (IEM) and NOAA MRMS

- **Primary:** Iowa Environmental Mesonet (IEM) public NEXRAD tile services (`https://mesonet.agron.iastate.edu/c/tile.py/1.0.0/`): TMS composite layers `ridge::USCOMP-N0Q-...` for CONUS base reflectivity and single-site layers `ridge::{SITE}-N0B-...`; WMS-T loops (`n0q-t.cgi`, `ridge.cgi`, `eet.cgi`) supply timestamped composite frames for loops. No API key is used.
- **Optional MRMS backbone:** unsigned anonymous `s3://noaa-mrms-pds/` objects for 2-minute CONUS Composite Reflectivity, Azimuthal Shear / Rotation Tracks and MESH hail grids. MRMS GRIB2 decoding is optional; when the GRIB2 decoder library is absent or the feed is unreachable, MRMS layers are marked unavailable and the app keeps working with IEM tiles.
- Tiles are fetched on demand in background workers with cancellation and timeouts, cached on disk (radar and basemap subfolders, bounded to 500 files / 32 MB per cache and pruned), and never bundled in the repository. Attribution appears in the Radar Room footer: `Radar: IEM NEXRAD / NOAA MRMS` / basemap attribution as applicable.

### 3.2 Basemap tiles

- **Primary:** Esri World Dark Gray Base tiles (`https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}`), no API key.
- **Fallback:** OpenStreetMap standard tiles (`https://tile.openstreetmap.org/{z}/{x}/{y}.png`).
- If live tiles are unavailable, Radar Room falls back to its original schematic vector sketch (no network).
- **Attribution/terms:** Esri, HERE, Garmin, © OpenStreetMap contributors, and the GIS user community; OpenStreetMap data © OpenStreetMap contributors (ODbL). Tile use is subject to each provider's acceptable-use policy; MIST caches tiles locally only and does not redistribute them.

### 3.3 Live NEXRAD Level II archive and real-time chunks

- **Archive source:** completed NOAA NEXRAD Level II volumes from unsigned/anonymous `s3://unidata-nexrad-level2/` (HTTPS: `https://unidata-nexrad-level2.s3.amazonaws.com/{YYYY}/{MM}/{DD}/{STATION}/`). MIST lists the latest V06 object for a WSR-88D station, checks the previous UTC day when the current prefix is empty (date rollover around 00:00Z), rejects DTD/entity XML in listings, and downloads into a local cache (at most three recent volumes per station).
- **Real-time chunk source:** unsigned/anonymous `s3://unidata-nexrad-level2-chunks/` delivers `S` (start/header), `I` (intermediate sweeps) and `E` (end) chunks. MIST assembles chunks incrementally in memory with clean scan rollover, so lowest-tilt sweeps render within seconds while the rest of the volume arrives. `ChunkAssemblyState` records progress. Assembly, parsing and decoding run off the UI thread with cancellation.
- **Processing:** pure-Python gzip/bzip2 Archive II message splitting and Message 31 dual-pol decoding (`mist_weather/radar/live_nexrad.py`) produce reflectivity, base/storm-relative velocity (with Nyquist dealiasing), correlation coefficient, ZDR, KDP and derived echo-top/VIL/hydrometeor products. The decoder guards corrupt/truncated frames, empty sweeps and malformed radials; unsupported or empty products show an explicit error rather than invented data. Live volumes are cached locally and not redistributed.
- **Rights:** NOAA NEXRAD Level II data are U.S. Government works in the public domain. MIST is not an official warning product.

### 3.4 GOES-19 satellite and GLM lightning

- **Source:** all GOES-East endpoints use `s3://noaa-goes19/`. MIST ingests GOES-19 ABI Band 13 (Clean IR, `ABI-L2-CMIPC`) and Band 02 (Visible, `ABI-L2-CMIPF`) for satellite overlays aligned to the radar viewport, plus GOES-19 GLM lightning / strike density for rolling lightning-jump rate detection per storm cell and watch-list radius.
- **Fallback:** when the S3 feed is offline, timeout expires or a decoder is absent, satellite and GLM layers show explicit unavailable states; they never block the UI thread or invent imagery/strikes.
- **Rights:** NOAA GOES-19 ABI/GLM data are U.S. Government works in the public domain.

## 4. Sample city and sample weather fixtures

`sample-cedar-valley` (“Cedar Valley, CO”) is **fictional**. Its forecast, observation and alert fixtures in `mist_weather/data/fixtures/` are synthetic; the banner, top-bar pill, presentation bar and AI answer all label them sample data. The fixture contains a deliberate missing 4 PM rain-chance value to exercise the dry-window gap rule. Sample alerts are marked “sample · not checked”; the sample city never claims an official all-clear. Sample fixtures are used only in explicit REPLAY/demo/sample mode; LIVE mode cannot display them, and selecting a sample place automatically switches to REPLAY.

## 5. Local and private-network AI — what is sent and where

- AI is **off by default**. No model is downloaded, started or configured by MIST or its installer. No API key is required by MIST.
- Supported server types: **Ollama**, **LM Studio**, **llama-server**, **vLLM** and **OpenAI-compatible** endpoints. Defaults are loopback: Ollama `http://127.0.0.1:11434`, LM Studio `http://127.0.0.1:1234/v1`, llama-server `http://127.0.0.1:8080/v1`, vLLM/OpenAI-compatible `http://127.0.0.1:8000/v1`. `MIST_OLLAMA_URL` and `MIST_LMSTUDIO_URL` override defaults. Tool-call loops in `lmstudio.py` and `ollama.py` are bounded by round count, one overall deadline and cancellation checks.
- **Read-only MCP server (opt-in, off by default):** `mist-weather --mcp` serves JSON-RPC 2.0 over stdio; `--mcp-http` serves the same read-only tools on a loopback address from config (`mcp_host`, default `127.0.0.1`, `mcp_port`, default `8765`). The server exposes `get_live_weather_snapshot`, `get_active_alerts`, `get_tracked_storm_cells`, `get_watchlist_impacts` and `get_spc_and_afd_summary`; no write, shell, browse or file tools exist. The standalone server fetches NWS weather/alerts for the active saved location and reports unavailable/stale data explicitly; it sends no data to third parties.
- **Allowed destinations:** loopback (`127.0.0.1`, `localhost`, `::1`), RFC1918/private/link-local LAN addresses, Tailscale (`100.64.0.0/10` or `*.ts.net`) and mDNS (`*.local`) hosts. Public internet hosts, lookalike hostnames, credentials in URLs, queries/fragments and non-`http`/`https` schemes are rejected by `validate_endpoint_url()`. A LAN/Tailscale endpoint is an explicit user choice; the default remains loopback.
- When AI is enabled, MIST sends the configured model server a bounded compact structured snapshot (place, timezone, units, local times, active/selected forecast periods, selected layer/scan/slice and sample, data freshness, mode, source IDs and URLs, saved-city summaries, live-radar status, supplemental metrics and alert summaries) plus the user's question and read-only tool results. It does not send shell access, arbitrary files, credentials or browsing capability.
- Local model servers do not call the internet as part of MIST's use. MIST does not add telemetry or analytics.
- Answers are validated in code. Invented numbers, unknown citations, wrong place/time, dropped disclosure, malformed/incomplete streams, timeouts or server errors produce a deterministic answer with sources. Official warnings bypass AI entirely. Stream cancellation aborts the request and blocks late chunks.

## 6. Basemap and original assets

The Radar Room includes an original schematic vector basemap (region outline, river, town dots, interstate shields, radar ring and graticule) used as fallback or when tiles are unavailable. Live tile basemaps are fetched at runtime from Esri/OpenStreetMap as described above and cached locally; no third-party tile images are bundled in the repository. The MIST icon (`assets/mist-icon.svg`, copied to `mist_weather/assets/mist-icon.svg`) is original. No branding, imagery or assets from the earlier concept images are included; those mockups were visual references only.
