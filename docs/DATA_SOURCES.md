# Data sources, provenance and rights

This document records exactly where MIST's data comes from, how it is transformed, what crosses the network, and what rights apply.

## 1. Live weather — National Weather Service API

Base URL: `https://api.weather.gov` (see `mist_weather/providers/nws.py`).

Requests are made only for the selected place:

| Purpose | Endpoint (after `/points/{lat},{lon}` lookup) |
| --- | --- |
| Hourly forecast | the `forecastHourly` URL returned by `/points`, normally `/gridpoints/{wfo}/{x},{y}/forecast/hourly` |
| Daily forecast | the `forecast` URL returned by `/points`, normally `/gridpoints/{wfo}/{x},{y}/forecast` |
| Latest observation | `/stations/{stationId}/observations/latest` for the nearest station returned by `/points` |
| Alerts | `/alerts/active?point={lat},{lon}` |

- **Identification:** requests send a `User-Agent`. The default is `(mist-weather, local development; contact: local user)`. Set `MIST_WEATHER_USER_AGENT` to identify your own deployment; NWS asks clients to identify themselves and provide contact information.
- **Timeouts and retries:** bounded connect/read timeouts and a small bounded retry policy in the provider; failed requests become explicit unavailable states, not empty results.
- **Records:** forecast periods, observations and alerts each carry a stable source ID or URL, source, product type, place, units, valid/observation time, fetch time and provenance. All times are stored in UTC (`Z`) and localized only in the UI.
- **Units:** NWS values are normalized into MIST units (temperature °F, wind mph, pressure inHg where supplied, visibility miles, etc.) with the original unit recorded. Fields the provider does not supply stay `None`; MIST does not substitute zero. “Feels like” and dew point are shown only when provided (or are clearly marked derived where applicable). The NWS observation used in testing did not report a condition string; MIST displayed “Condition not reported” rather than inventing one.
- **Caching:** SQLite metadata and cached responses live in `~/.local/share/mist-weather/` (`MIST_HOME` overrides). Freshness is tracked separately for forecasts, observations and alerts. Stale cache is shown with its age. Live mode never silently falls back to sample data.
- **Alerts:** statuses include active, updated, cancelled, expired, no active alerts returned, and feed unavailable. An alert without geometry is still listed with its text, authority, area and times. “No active alerts returned” is distinct from “feed unavailable”, and neither is shown as an all-clear when the feed is unavailable or when the place is the fictional sample city (`sample · not checked`).
- **Rights:** NWS information is a U.S. Government work and is in the public domain in the United States. MIST is not affiliated with or endorsed by NOAA or the National Weather Service. NWS data is advisory; official warnings remain the authority.

## 2. Storm archive — NOAA NEXRAD Level II (KTLX, 20 May 2013)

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
- Reflectivity only; radial velocity is excluded from v1 because sign conventions, aliasing and a single-radar wind field are not validated here.
- The pack is a derived research/education replay, not an official warning product and not the raw archive.

### 2.4 Independent reference samples

`manifest.json` → `reference_samples` holds six locations with both the gridded voxel value (`grid_dbz`, nearest-gate splat used by MIST) and an independent polar-domain reference (`reference_dbz`, nearest gate to the voxel centre via a direct Level II `Level2File` lookup). Tests require:

- the pack's `sample_volume()` value equals `grid_dbz` (within 0.02 dBZ), and
- the gridded and polar-reference values agree within **10 dBZ**, with at least one sample within 1 dBZ.

The tolerance is documented rather than hidden: the two lookups use different nearest-neighbour sampling conventions and can select adjacent gates near a tight reflectivity gradient. High-gradient samples differ by up to 9.5 dBZ. They are suitable for checking the pack builder and detector against an independent decoder, not for calibration-grade comparisons. `sample_volume()` reports the actual stored gate's sweep, azimuth, range and derivation, not the polar reference's.

### 2.5 Attribution and rights

> NOAA National Centers for Environmental Information (NCEI) and NOAA National Weather Service. NEXRAD Level II data are U.S. Government works in the public domain. This compact pack redistributes derived reflectivity grids, not raw archive files, and is not an official warning product.

Attribution is also shown in the Radar Room footer, Storm Lab offline-pack card, and manifest.

## 3. Sample city and sample weather fixtures

`sample-cedar-valley` (“Cedar Valley, CO”) is **fictional**. Its forecast, observation and alert fixtures in `mist_weather/data/fixtures/` are synthetic; the banner, top-bar pill, presentation bar and AI answer all label them sample data. The fixture contains a deliberate missing 4 PM rain-chance value to exercise the dry-window gap rule. Sample alerts are marked “sample · not checked”; the sample city never claims an official all-clear.

## 4. Local AI — what is sent and where

- AI is **off by default**. No model is downloaded, started or configured by MIST or its installer.
- Supported servers are **literal loopback only**: Ollama (`http://127.0.0.1:11434` by default) and LM Studio (`http://127.0.0.1:1234/v1` by default). `validate_loopback_url()` rejects any non-loopback host, including hostnames that merely start with `127.0.0.1`.
- When AI is enabled, MIST sends the local model a compact structured snapshot (place, timezone, units, local times, active/selected forecast periods, selected layer/scan/slice and sample, data freshness, mode, source IDs and URLs) plus the user's question and tool results. It does not send shell access, arbitrary files, credentials or browsing capability.
- Local model servers do not call the internet as part of MIST's use. MIST does not add telemetry or analytics.
- Answers are validated in code. Invented numbers, unknown citations, wrong place/time, timeouts or server errors produce a deterministic answer with sources. Official warnings bypass AI entirely.

## 5. Basemap and original assets

The 2D map in Radar Room is drawn from original vector geometry in this project (region outline, river, town dots, interstate shields, radar ring and graticule). No map tiles or third-party basemap datasets are fetched, bundled or cached. The MIST icon (`assets/mist-icon.svg`, copied to `mist_weather/assets/mist-icon.svg`) is original. No branding, imagery or assets from the earlier concept images are included; those mockups were visual references only.
