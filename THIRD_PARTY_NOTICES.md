# Third-party notices and attribution

MIST's own source code, icon, theme, vector basemap, renderer and deterministic analysis code are original to this project. No license file has been selected for the original code in this repository; do not redistribute the project as a whole without deciding its license. The components and data below retain their own terms.

## Runtime dependencies

| Component | Version tested | License (upstream) | Use |
| --- | --- | --- | --- |
| Qt for Python / PySide6 (Essentials, Addons, shiboken6) | 6.12.1 | LGPL-3.0 / GPL-3.0 / commercial (Qt Company) | Native UI, widgets, OpenGL widget |
| NumPy | 2.5.5 | BSD-3-Clause | Arrays, grid math, rendering data |
| Requests (+ urllib3, certifi, charset-normalizer, idna) | 2.34.2 (+ dependencies) | Apache-2.0 (Requests); MIT (urllib3, charset-normalizer, idna); MPL-2.0 (certifi) | HTTPS calls to NWS and loopback AI servers |

Packaged PySide6 extras installed by pip include `PySide6_Addons`, `PySide6_Essentials`, `PySide6_Pdf`, `PySide6_WebEngine` and `shiboken6`; MIST uses QtWidgets, QtGui, QtCore, QtOpenGLWidgets and QtNetwork transitively, not WebEngine. Review Qt's LGPL obligations (notices, relinking/ replacement rights, source availability) before redistributing binaries.

## Development / pack-building dependencies (not required at runtime)

| Component | Version tested | License (upstream) | Use |
| --- | --- | --- | --- |
| pytest | >= 8 | MIT | Tests |
| MetPy | 1.7.1 | BSD-3-Clause | Build-time NEXRAD Level II decoder in `tools/build_storm_pack.py` |

## Weather data

### National Weather Service API

- Source: U.S. National Weather Service, `https://api.weather.gov` (forecast, observations, alerts).
- Terms: U.S. Government work; public domain in the United States. NWS requests client identification via `User-Agent`; MIST sends one and allows `MIST_WEATHER_USER_AGENT` to override it.
- Attribution: NOAA / National Weather Service. MIST is not affiliated with or endorsed by NOAA or the NWS. NWS data and warnings remain the official source.

### NOAA NEXRAD Level II archive — KTLX, 20 May 2013

- Source: NOAA NEXRAD Level II archive, accessed through the Unidata public S3 mirror at `https://unidata-nexrad-level2.s3.amazonaws.com/2013/05/20/KTLX/`.
- Objects: `KTLX20130520_201229_V06.gz`, `KTLX20130520_201643_V06.gz` (documented missing slot, not bundled), `KTLX20130520_202058_V06.gz`, `KTLX20130520_202928_V06.gz`, `KTLX20130520_203800_V06.gz`. URLs, sizes and SHA-256 hashes are in `mist_weather/data/storm_pack/manifest.json`.
- Terms/attribution (also in the manifest):

  > NOAA National Centers for Environmental Information (NCEI) and NOAA National Weather Service. NEXRAD Level II data are U.S. Government works in the public domain. This compact pack redistributes derived reflectivity grids, not raw archive files, and is not an official warning product.

- The compact `.npz` grids are derived data produced by MIST's pack builder; raw archive files are not redistributed.

## Map and other assets

- No third-party map tiles, satellite imagery, basemap data, cloud photographs, icon sets or fonts are bundled. The Radar Room basemap is an original schematic vector drawing, and the MIST icon is original SVG.
- No branding, screenshots or assets from the earlier concept images are used. Those concept images were treated as visual references only, not as data or copied artwork.

## Local AI servers

MIST does not bundle or redistribute Ollama, LM Studio or any model weights. Those are separate products with their own licenses; the user installs and runs them locally.
