# Third-party notices and attribution

MIST's own source code, icon, theme, vector basemap, renderers and deterministic analysis code are original to this project. No license file has been selected for the original code in this repository; do not redistribute the project as a whole without deciding its license. The components, services and data below retain their own terms.

## Runtime dependencies

| Component | Version tested | License (upstream) | Use |
| --- | --- | --- | --- |
| Qt for Python / PySide6 (Essentials, Addons, shiboken6) | 6.12.1 | LGPL-3.0 / GPL-3.0 / commercial (Qt Company) | Native UI, widgets, OpenGL widget |
| NumPy | 2.5.5 | BSD-3-Clause | Arrays, grid math, rendering data |
| Requests (+ urllib3, certifi, charset-normalizer, idna) | 2.34.2 (+ dependencies) | Apache-2.0 (Requests); MIT (urllib3, charset-normalizer, idna); MPL-2.0 (certifi) | HTTPS calls to weather, geocoding, radar and model endpoints |

Packaged PySide6 extras installed by pip include `PySide6_Addons`, `PySide6_Essentials`, `PySide6_Pdf`, `PySide6_WebEngine` and `shiboken6`; MIST uses QtWidgets, QtGui, QtCore, QtOpenGLWidgets and QtNetwork transitively, not WebEngine. Review Qt's LGPL obligations (notices, relinking/replacement rights, source availability) before redistributing binaries.

## Development / pack-building dependencies (not required at runtime)

| Component | Version tested | License (upstream) | Use |
| --- | --- | --- | --- |
| pytest | >= 8 | MIT | Tests |
| MetPy | 1.7.1 | BSD-3-Clause | Build-time NEXRAD Level II decoder in `tools/build_storm_pack.py` |

MIST's live NEXRAD decoder is pure Python and does not require MetPy.

## Weather data and network services

MIST makes keyless HTTP requests to the services below only when needed (live refresh, place search, live radar tiles, live NEXRAD fetch, or the user's configured AI server). No API key, account or subscription is used. Data/tile caches are local and bounded.

### National Weather Service API

- Source: U.S. National Weather Service, `https://api.weather.gov` (forecast, observations, alerts).
- Terms: U.S. Government work; public domain in the United States. NWS requests client identification via `User-Agent`; MIST sends one and allows `MIST_WEATHER_USER_AGENT` to override it.
- Attribution: NOAA / National Weather Service. MIST is not affiliated with or endorsed by NOAA or the NWS. NWS data and warnings remain the official source.

### Open-Meteo

- Source: `https://api.open-meteo.com/v1/forecast` (enrichment and forecast fallback) and `https://air-quality-api.open-meteo.com/v1/air-quality` (US AQI, PM2.5, ozone).
- Attribution: Open-Meteo (open-meteo.com) — free keyless weather and air-quality API, CC BY 4.0 attribution.
- Use: supplementary environment metrics for Today and forecast fallback when NWS gridpoints fail or are unavailable; NWS alerts are never overwritten.

### Geocoding

- Open-Meteo Geocoding API (`https://geocoding-api.open-meteo.com/v1/search`) for city/state names; attribution as above.
- Zippopotam.us (`https://api.zippopotam.us/us/{zip}`) for US ZIP codes.
- OpenStreetMap Nominatim (`https://nominatim.openstreetmap.org/search`, `/reverse`) as fallback; data © OpenStreetMap contributors, ODbL.

### Live radar and basemap tiles

- RainViewer public weather-maps API (`https://api.rainviewer.com/public/weather-maps.json`) and tile host (`https://tilecache.rainviewer.com`); keyless observed and nowcast composite frames. Attribution shown in Radar Room.
- Iowa Environmental Mesonet (IEM) NEXRAD tile cache (`https://mesonet.agron.iastate.edu/cache/tile.py/1.0.0/nexrad-n0q-900913/{z}/{x}/{y}.png`) as single-frame fallback; attribution: Iowa Environmental Mesonet / NOAA NEXRAD.
- Esri World Dark Gray Base tiles (`https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}`) with OpenStreetMap standard tiles (`https://tile.openstreetmap.org/{z}/{x}/{y}.png`) fallback. Attribution: Esri, HERE, Garmin, © OpenStreetMap contributors, and the GIS user community; OpenStreetMap data © OpenStreetMap contributors (ODbL).
- MIST fetches tiles at runtime and caches them locally under its cache directory; it does not bundle or redistribute tile images. Use of public tile services is subject to each provider's terms and acceptable-use policy.

### NOAA NEXRAD Level II archive — historical KTLX, 20 May 2013

- Source: NOAA NEXRAD Level II archive, accessed through the Unidata public S3 mirror at `https://unidata-nexrad-level2.s3.amazonaws.com/2013/05/20/KTLX/`.
- Objects: `KTLX20130520_201229_V06.gz`, `KTLX20130520_201643_V06.gz` (documented missing slot, not bundled), `KTLX20130520_202058_V06.gz`, `KTLX20130520_202928_V06.gz`, `KTLX20130520_203800_V06.gz`. URLs, sizes and SHA-256 hashes are in `mist_weather/data/storm_pack/manifest.json`.
- Terms/attribution (also in the manifest):

  > NOAA National Centers for Environmental Information (NCEI) and NOAA National Weather Service. NEXRAD Level II data are U.S. Government works in the public domain. This compact pack redistributes derived reflectivity grids, not raw archive files, and is not an official warning product.

- The compact `.npz` grids are derived data produced by MIST's pack builder; raw archive files are not redistributed.

### NOAA NEXRAD Level II — live Storm Lab

- Source: NOAA NEXRAD Level II archive through the Unidata public S3 mirror (`https://unidata-nexrad-level2.s3.amazonaws.com/`), latest V06 reflectivity object for the selected WSR-88D station.
- Terms: U.S. Government work; public domain in the United States. Live volumes are downloaded and cached locally (bounded) and decoded by MIST; they are not redistributed by the repository. MIST is not an official warning product.

## Map and other assets

- No third-party map tiles, satellite imagery, basemap data, cloud photographs, icon sets or fonts are bundled in the repository. Live tiles are fetched at runtime and cached locally. The built-in Radar Room vector basemap is an original schematic drawing used as fallback, and the MIST icon is original SVG.
- No branding, screenshots or assets from the earlier concept images are used. Those concept images were treated as visual references only, not as data or copied artwork.

## Local and private-network AI servers

MIST does not bundle or redistribute Ollama, LM Studio, llama.cpp/llama-server, vLLM or any model weights. Those are separate products with their own licenses; the user installs and runs them locally or on a private LAN/Tailscale/mDNS host. MIST rejects public internet model endpoints and sends no credentials or files. No model is downloaded, started or configured by MIST or its installer. Local AI is off by default.
