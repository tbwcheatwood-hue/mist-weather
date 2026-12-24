"""Reflectivity colour scale, in dBZ. Used by 2D maps, the GL volume and legends.

Dark-mode atmospheric grading: slate-blue -> cyan-teal -> emerald -> yellow ->
molten orange -> crimson -> magenta, with a smooth threshold alpha ramp so weak
echoes fade in gracefully instead of popping.
"""
from __future__ import annotations

import numpy as np

from ..contracts import QUALITY_GATE, QUALITY_GRIDDED

# (dBZ, (R, G, B)) stops. Low values are deep slate-blue; severe cores run to magenta.
DBZ_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (-30.0, (10, 16, 30)),
    (-10.0, (20, 38, 76)),
    (0.0, (24, 72, 128)),
    (10.0, (24, 148, 196)),
    (20.0, (20, 184, 166)),
    (30.0, (40, 190, 110)),
    (40.0, (214, 222, 64)),
    (50.0, (250, 150, 34)),
    (60.0, (238, 58, 52)),
    (70.0, (196, 44, 168)),
    (80.0, (246, 178, 244)),
]

# Dark-mode palette used for the 10-75 dBZ legend and bar.
COLORMAP_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (10.0, (24, 148, 196)),
    (15.0, (20, 176, 178)),
    (20.0, (20, 184, 166)),
    (25.0, (38, 186, 132)),
    (30.0, (64, 194, 96)),
    (40.0, (214, 222, 64)),
    (50.0, (250, 150, 34)),
    (55.0, (248, 92, 36)),
    (60.0, (238, 58, 52)),
    (65.0, (212, 44, 118)),
    (70.0, (196, 44, 168)),
    (75.0, (222, 96, 226)),
]

LEGEND_STEPS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
COLORBAR_TICKS = [10, 20, 30, 40, 50, 60, 75]
ALPHA_RAMP_DBZ = (-5.0, 22.0)

ACCESSIBLE_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (-30.0, (8, 12, 30)),
    (0.0, (26, 60, 120)),
    (15.0, (0, 130, 190)),
    (25.0, (0, 175, 170)),
    (35.0, (170, 210, 60)),
    (45.0, (255, 205, 40)),
    (55.0, (255, 120, 20)),
    (65.0, (230, 30, 90)),
    (80.0, (255, 220, 255)),
]


def _stops(accessible: bool = False) -> list[tuple[float, tuple[int, int, int]]]:
    return ACCESSIBLE_STOPS if accessible else DBZ_STOPS


def dbz_to_rgb(dbz: np.ndarray | float, accessible: bool = False) -> np.ndarray:
    """Map dBZ to uint8 RGB. NaN maps to transparent black."""
    arr = np.asarray(dbz, dtype=np.float32)
    stops = _stops(accessible)
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    finite = np.isfinite(arr)
    filled = np.where(finite, arr, -30.0)
    out = np.zeros(arr.shape + (3,), dtype=np.float32)
    for channel in range(3):
        ys = np.array([s[1][channel] for s in stops], dtype=np.float32)
        out[..., channel] = np.interp(filled, xs, ys)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return np.where(finite[..., None], out, 0).astype(np.uint8)


def dbz_alpha_strength(dbz: np.ndarray | float) -> np.ndarray:
    """Smooth 0..1 opacity ramp for a reflectivity value (dark-mode grading)."""
    raw = np.asarray(dbz, dtype=np.float32)
    arr = np.where(np.isfinite(raw), raw, -30.0)
    lo, hi = ALPHA_RAMP_DBZ
    t = np.clip((arr - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    # Smoothstep so the outer mist skirts fade in without a hard edge.
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def volume_alpha_strength(dbz: np.ndarray | float) -> np.ndarray:
    """Density profile for the 3D raymarcher (soft skirts, dense cores)."""
    raw = np.asarray(dbz, dtype=np.float32)
    arr = np.where(np.isfinite(raw), raw, -30.0)
    t = np.clip((arr - 5.0) / 55.0, 0.0, 1.0)
    return np.power(t, 1.55).astype(np.float32)


def dbz_to_rgba_volume(dbz: np.ndarray, quality: np.ndarray, accessible: bool = False) -> np.ndarray:
    """RGBA8 volume for the GL ray marcher. Alpha 0 = unknown space."""
    rgb = dbz_to_rgb(dbz, accessible=accessible)
    rgba = np.zeros(rgb.shape[:3] + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    q = np.asarray(quality)
    # Volume alpha profile: translucent misty skirts (15-30 dBZ) and dense
    # glowing cores (55-75 dBZ) so the raymarcher builds a soft cloud.
    arr = np.asarray(dbz, dtype=np.float32)
    finite = np.isfinite(arr)
    t = np.clip((np.where(finite, arr, -30.0) - 5.0) / 55.0, 0.0, 1.0)
    strength = np.where(finite, np.power(t, 1.55), 0.0).astype(np.float32)
    alpha = np.zeros(arr.shape, dtype=np.float32)
    gate = q == QUALITY_GATE
    gridded = q == QUALITY_GRIDDED
    alpha[gate] = (0.94 * strength)[gate]
    alpha[gridded] = (0.60 * strength)[gridded]
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return rgba


def dbz_to_rgba_image(dbz: np.ndarray, quality: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """RGBA8 flat image for 2D maps. Alpha 0 = blank, never clear-air colour."""
    rgb = dbz_to_rgb(dbz)
    rgba = np.zeros(rgb.shape[:-1] + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    q = np.asarray(quality)
    arr = np.asarray(dbz, dtype=np.float32)
    finite = np.isfinite(arr)
    strength = np.clip((np.where(finite, arr, -30.0) + 5.0) / 18.0, 0.30, 1.0)
    alpha = np.where(q == QUALITY_GATE, 0.94, np.where(q == QUALITY_GRIDDED, 0.66, 0.0)) * strength
    alpha = np.where(finite, alpha, 0.0)
    rgba[..., 3] = np.clip(alpha * opacity * 255.0, 0, 255).astype(np.uint8)
    return rgba


def legend_entries(accessible: bool = False) -> list[tuple[int, str]]:
    stops = _stops(accessible)
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    entries: list[tuple[int, str]] = []
    for step in LEGEND_STEPS:
        rgb = [int(np.interp(step, xs, [s[1][c] for s in stops])) for c in range(3)]
        entries.append((step, "#%02x%02x%02x" % tuple(rgb)))
    return entries


def colorbar_stops_hex() -> list[tuple[float, str]]:
    """Return the 10-75 dBZ stops as CSS hex strings for Qt gradients."""
    return [(float(dbz), "#%02x%02x%02x" % rgb) for dbz, rgb in COLORMAP_STOPS]


def sample_dbz_color(dbz: float, *, min_dbz: float = 10.0, max_dbz: float = 75.0) -> str:
    """Hex colour for one dBZ value along the dark-mode palette."""
    xs = np.array([s[0] for s in COLORMAP_STOPS], dtype=np.float32)
    rgb = [int(np.interp(float(dbz), xs, [s[1][c] for s in COLORMAP_STOPS])) for c in range(3)]
    return "#%02x%02x%02x" % tuple(rgb)


# ---------------------------------------------------------------------------
# Base velocity colour scale, in m/s. Standard Doppler convention: green =
# inbound (negative, toward the radar), red = outbound (positive), grey near
# zero. Missing data stays transparent.
# ---------------------------------------------------------------------------
PRODUCT_REFLECTIVITY = "reflectivity"
PRODUCT_VELOCITY = "velocity"

VELOCITY_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (-75.0, (0, 236, 140)),
    (-60.0, (0, 200, 110)),
    (-40.0, (20, 160, 86)),
    (-20.0, (28, 112, 78)),
    (-5.0, (44, 78, 78)),
    (0.0, (86, 92, 100)),
    (5.0, (94, 76, 72)),
    (20.0, (146, 62, 54)),
    (40.0, (212, 58, 50)),
    (60.0, (252, 120, 110)),
    (75.0, (255, 186, 176)),
]
VELOCITY_LEGEND_TICKS = (-60, -40, -20, 0, 20, 40, 60)
VELOCITY_ALPHA_SCALE = (0.62, 0.94)  # gridded / gate alpha at full strength


def radar_product(value: object = None) -> str:
    """Normalise a product name or volume/scan object to reflectivity|velocity."""
    if value is None:
        return PRODUCT_REFLECTIVITY
    scan = getattr(value, "scan", value)
    text = getattr(scan, "product", scan)
    return PRODUCT_VELOCITY if str(text or "").strip().lower().startswith("vel") else PRODUCT_REFLECTIVITY


def product_of_volume(volume: object) -> str:
    return radar_product(volume)


def product_title_units(product: object = None) -> tuple[str, str]:
    if radar_product(product) == PRODUCT_VELOCITY:
        return "Base velocity", "m/s"
    return "Reflectivity", "dBZ"


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


def velocity_to_rgb(vel: np.ndarray | float) -> np.ndarray:
    """Map velocity (m/s) to uint8 RGB. NaN maps to transparent black."""
    arr = np.asarray(vel, dtype=np.float32)
    xs = np.array([s[0] for s in VELOCITY_STOPS], dtype=np.float32)
    finite = np.isfinite(arr)
    filled = np.where(finite, arr, 0.0)
    out = np.zeros(arr.shape + (3,), dtype=np.float32)
    for channel in range(3):
        ys = np.array([s[1][channel] for s in VELOCITY_STOPS], dtype=np.float32)
        out[..., channel] = np.interp(filled, xs, ys)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return np.where(finite[..., None], out, 0).astype(np.uint8)


def velocity_to_rgba_volume(vel: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """RGBA8 volume for the GL ray marcher. Alpha 0 = unknown space."""
    rgb = velocity_to_rgb(vel)
    rgba = np.zeros(rgb.shape[:3] + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    q = np.asarray(quality)
    arr = np.asarray(vel, dtype=np.float32)
    finite = np.isfinite(arr)
    # Near-zero velocities fade slightly so the grey zero line does not hide
    # the green/red couplet; real missing data stays fully transparent.
    strength = np.where(finite, np.clip(0.55 + np.abs(np.nan_to_num(arr, nan=0.0)) / 70.0, 0.55, 1.0), 0.0)
    lo, hi = VELOCITY_ALPHA_SCALE
    alpha = np.zeros(arr.shape, dtype=np.float32)
    gate = q == QUALITY_GATE
    gridded = q == QUALITY_GRIDDED
    alpha[gate] = (hi * strength)[gate]
    alpha[gridded] = (lo * strength)[gridded]
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return rgba


def velocity_to_rgba_image(vel: np.ndarray, quality: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """RGBA8 flat image for 2D maps. Alpha 0 = missing."""
    arr = np.asarray(vel, dtype=np.float32)
    rgb = velocity_to_rgb(arr)
    rgba = np.zeros(rgb.shape[:-1] + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    q = np.asarray(quality)
    lo, hi = VELOCITY_ALPHA_SCALE
    alpha = np.where(q == QUALITY_GATE, hi, np.where(q == QUALITY_GRIDDED, lo, 0.0))
    alpha = np.where(np.isfinite(arr), alpha, 0.0)
    rgba[..., 3] = np.clip(alpha * opacity * 255.0, 0, 255).astype(np.uint8)
    return rgba


def velocity_legend_entries() -> list[tuple[int, str]]:
    xs = np.array([s[0] for s in VELOCITY_STOPS], dtype=np.float32)
    entries: list[tuple[int, str]] = []
    for step in VELOCITY_LEGEND_TICKS:
        rgb = tuple(int(np.interp(step, xs, [s[1][c] for s in VELOCITY_STOPS])) for c in range(3))
        entries.append((int(step), _hex(rgb)))
    return entries


def velocity_colorbar_stops_hex() -> list[tuple[float, str]]:
    return [(float(v), _hex(rgb)) for v, rgb in VELOCITY_STOPS]


def legend_entries_for_product(product: object = None, accessible: bool = False) -> list[tuple[int, str]]:
    if radar_product(product) == PRODUCT_VELOCITY:
        return velocity_legend_entries()
    return legend_entries(accessible)


def colorbar_stops_for_product(product: object = None) -> list[tuple[float, str]]:
    if radar_product(product) == PRODUCT_VELOCITY:
        return velocity_colorbar_stops_hex()
    return colorbar_stops_hex()


def legend_ticks_for_product(product: object = None) -> tuple[int, ...]:
    if radar_product(product) == PRODUCT_VELOCITY:
        return VELOCITY_LEGEND_TICKS
    return (10, 20, 30, 40, 50, 60, 75)


__all__ = [
    "ACCESSIBLE_STOPS",
    "ALPHA_RAMP_DBZ",
    "COLORMAP_STOPS",
    "COLORBAR_TICKS",
    "DBZ_STOPS",
    "LEGEND_STEPS",
    "PRODUCT_REFLECTIVITY",
    "PRODUCT_VELOCITY",
    "VELOCITY_LEGEND_TICKS",
    "VELOCITY_STOPS",
    "colorbar_stops_for_product",
    "colorbar_stops_hex",
    "dbz_alpha_strength",
    "dbz_to_rgb",
    "dbz_to_rgba_image",
    "dbz_to_rgba_volume",
    "legend_entries",
    "legend_entries_for_product",
    "legend_ticks_for_product",
    "product_of_volume",
    "product_title_units",
    "radar_product",
    "sample_dbz_color",
    "velocity_colorbar_stops_hex",
    "velocity_legend_entries",
    "velocity_to_rgb",
    "velocity_to_rgba_image",
    "velocity_to_rgba_volume",
]


# ---------------------------------------------------------------------------
# Dual-pol and derived-product ramps (v0.3.0)
# ---------------------------------------------------------------------------
from ..contracts import RadarProduct, RADAR_PRODUCT_META  # noqa: E402

PRODUCT_STOPS: dict[str, list[tuple[float, tuple[int, int, int]]]] = {
    "CC": [
        (0.20, (120, 20, 140)), (0.50, (40, 60, 160)), (0.70, (40, 140, 190)),
        (0.80, (90, 190, 150)), (0.90, (190, 220, 90)), (0.95, (250, 170, 40)),
        (1.00, (240, 60, 50)), (1.05, (255, 230, 230)),
    ],
    "ZDR": [
        (-4.0, (60, 30, 130)), (-2.0, (20, 90, 190)), (-1.0, (30, 160, 200)),
        (0.0, (90, 190, 190)), (0.5, (120, 210, 120)), (1.0, (240, 220, 70)),
        (2.0, (250, 150, 40)), (4.0, (235, 60, 50)), (8.0, (255, 225, 240)),
    ],
    "KDP": [
        (-2.0, (60, 40, 90)), (-1.0, (40, 70, 150)), (0.0, (90, 100, 110)),
        (0.5, (40, 170, 170)), (1.0, (90, 200, 100)), (2.0, (245, 210, 60)),
        (3.5, (250, 130, 30)), (5.0, (230, 40, 60)), (7.0, (255, 210, 250)),
    ],
    "ET": [
        (0.0, (20, 40, 70)), (10.0, (20, 100, 150)), (20.0, (20, 170, 170)),
        (30.0, (100, 200, 90)), (40.0, (240, 220, 60)), (50.0, (250, 140, 30)),
        (60.0, (230, 50, 60)), (70.0, (255, 210, 250)),
    ],
    "VIL": [
        (0.0, (20, 40, 70)), (5.0, (20, 110, 160)), (15.0, (20, 170, 160)),
        (25.0, (80, 195, 100)), (35.0, (240, 220, 60)), (50.0, (250, 140, 30)),
        (65.0, (230, 50, 60)), (80.0, (255, 210, 250)),
    ],
    "HC": [
        (0.0, (70, 70, 80)), (1.0, (40, 130, 200)), (2.0, (30, 170, 180)),
        (3.0, (60, 190, 110)), (4.0, (230, 220, 60)), (5.0, (245, 150, 40)),
        (6.0, (220, 60, 60)), (7.0, (190, 60, 180)), (8.0, (245, 150, 240)),
        (9.0, (180, 180, 190)), (10.0, (250, 250, 255)),
    ],
}
PRODUCT_LEGEND_TICKS: dict[str, tuple[float, ...]] = {
    "CC": (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0),
    "ZDR": (-2.0, -1.0, 0.0, 1.0, 2.0, 4.0),
    "KDP": (-1.0, 0.0, 1.0, 2.0, 3.0, 5.0),
    "ET": (10.0, 20.0, 30.0, 40.0, 50.0, 60.0),
    "VIL": (5.0, 15.0, 25.0, 35.0, 50.0, 65.0),
    "HC": (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
}
RF_PURPLE = (150, 40, 200)
TDS_COLOR = (255, 255, 255)
TDS_CC_THRESHOLD = 0.85
TDS_DBZ_THRESHOLD = 40.0


def normalize_product(value: object = None) -> RadarProduct:
    """Map names, enums, scans or volumes to a :class:`RadarProduct`."""
    if isinstance(value, RadarProduct):
        return value
    if value is None:
        return RadarProduct.REF
    scan = getattr(value, "scan", value)
    text = getattr(scan, "product", scan)
    if isinstance(text, RadarProduct):
        return text
    t = str(text or "REF").strip().upper()
    aliases = {
        "REFLECTIVITY": "REF", "REFL": "REF", "BASE REFLECTIVITY": "REF",
        "VELOCITY": "VEL", "BASE VELOCITY": "VEL", "BASE VELOCITY KT": "VEL",
        "SRV": "SRV", "STORM RELATIVE VELOCITY": "SRV", "STORM-RELATIVE VELOCITY": "SRV",
        "CC": "CC", "CORRELATION COEFFICIENT": "CC", "CORRELATION": "CC",
        "ZDR": "ZDR", "DIFFERENTIAL REFLECTIVITY": "ZDR",
        "KDP": "KDP", "SPECIFIC DIFFERENTIAL PHASE": "KDP",
        "ET": "ET", "ECHO TOP": "ET", "ECHO TOPS": "ET",
        "VIL": "VIL", "VERTICALLY INTEGRATED LIQUID": "VIL",
        "HC": "HC", "HYDROMETEOR CLASSIFICATION": "HC",
        "DUAL POL": "CC",
    }
    t = aliases.get(t, t)
    try:
        return RadarProduct(t)
    except ValueError:
        return RadarProduct.REF


def product_stops(product: object = None) -> list[tuple[float, tuple[int, int, int]]]:
    prod = normalize_product(product)
    if prod == RadarProduct.REF:
        return DBZ_STOPS
    if prod in (RadarProduct.VEL, RadarProduct.SRV):
        return VELOCITY_STOPS
    return PRODUCT_STOPS.get(prod.value, DBZ_STOPS)


def product_to_rgb(product: object, values: np.ndarray | float) -> np.ndarray:
    """Map any supported product to uint8 RGB. NaN stays transparent black."""
    prod = normalize_product(product)
    arr = np.asarray(values, dtype=np.float32)
    if prod == RadarProduct.REF:
        return dbz_to_rgb(arr)
    if prod in (RadarProduct.VEL, RadarProduct.SRV):
        return velocity_to_rgb(arr)
    stops = product_stops(prod)
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    finite = np.isfinite(arr)
    out = np.zeros(arr.shape + (3,), dtype=np.float32)
    filled = np.where(finite, arr, float(stops[0][0]))
    for channel in range(3):
        ys = np.array([s[1][channel] for s in stops], dtype=np.float32)
        out[..., channel] = np.interp(filled, xs, ys)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return np.where(finite[..., None], out, 0).astype(np.uint8)


def product_to_rgba_image(
    product: object,
    values: np.ndarray,
    quality: np.ndarray,
    opacity: float = 1.0,
    *,
    dbz: np.ndarray | None = None,
    rf_mask: np.ndarray | None = None,
) -> np.ndarray:
    """RGBA8 flat image for any product. Alpha 0 = missing/RF (never clear air)."""
    prod = normalize_product(product)
    if prod == RadarProduct.REF:
        rgba = dbz_to_rgba_image(values, quality, opacity)
        if rf_mask is not None and np.shape(rf_mask) == np.shape(values):
            rf = np.asarray(rf_mask, dtype=bool)
            rgba[rf, 0:3] = RF_PURPLE
            rgba[rf, 3] = int(0.85 * opacity * 255.0)
        return rgba
    if prod in (RadarProduct.VEL, RadarProduct.SRV):
        rgba = velocity_to_rgba_image(values, quality, opacity)
        if rf_mask is not None and np.shape(rf_mask) == np.shape(values):
            rf = np.asarray(rf_mask, dtype=bool)
            rgba[rf, 0:3] = RF_PURPLE
            rgba[rf, 3] = int(0.85 * opacity * 255.0)
        return rgba
    rgb = product_to_rgb(prod, values)
    rgba = np.zeros(rgb.shape[:-1] + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    q = np.asarray(quality)
    alpha = np.where(q == QUALITY_GATE, 0.94, np.where(q == QUALITY_GRIDDED, 0.66, 0.0))
    arr = np.asarray(values, dtype=np.float32)
    alpha = np.where(np.isfinite(arr), alpha, 0.0)
    if prod == RadarProduct.CC and dbz is not None and np.shape(dbz) == np.shape(values):
        tds = tds_mask(values, dbz)
        rgba[tds, 0:3] = TDS_COLOR
        alpha = np.where(tds, 1.0, alpha)
    if rf_mask is not None and np.shape(rf_mask) == np.shape(values):
        rf = np.asarray(rf_mask, dtype=bool)
        rgba[rf, 0:3] = RF_PURPLE
        alpha = np.where(rf, 0.85, alpha)
    rgba[..., 3] = np.clip(alpha * opacity * 255.0, 0, 255).astype(np.uint8)
    return rgba


def tds_mask(cc: np.ndarray, dbz: np.ndarray, *, cc_threshold: float = TDS_CC_THRESHOLD,
             dbz_threshold: float = TDS_DBZ_THRESHOLD) -> np.ndarray:
    """Tornadic debris signature: low CC co-located with high reflectivity."""
    c = np.asarray(cc, dtype=np.float32)
    d = np.asarray(dbz, dtype=np.float32)
    return np.isfinite(c) & np.isfinite(d) & (c < float(cc_threshold)) & (d >= float(dbz_threshold))


def locate_tds(cc: np.ndarray, dbz: np.ndarray) -> list[tuple[int, int, float, float]]:
    """Return ``(x, y, cc, dbz)`` at centres of low-CC/high-dBZ TDS clusters."""
    mask = tds_mask(cc, dbz)
    if not np.any(mask):
        return []
    ny, nx = mask.shape
    visited = np.zeros_like(mask)
    hits: list[tuple[int, int, float, float]] = []
    for y in range(ny):
        for x in range(nx):
            if not mask[y, x] or visited[y, x]:
                continue
            stack = [(y, x)]
            comp = []
            visited[y, x] = True
            while stack:
                cy, cx = stack.pop()
                comp.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        yy, xx = cy + dy, cx + dx
                        if 0 <= yy < ny and 0 <= xx < nx and mask[yy, xx] and not visited[yy, xx]:
                            visited[yy, xx] = True
                            stack.append((yy, xx))
            ys = [p[0] for p in comp]
            xs = [p[1] for p in comp]
            ay, ax = int(round(sum(ys) / len(ys))), int(round(sum(xs) / len(xs)))
            hits.append((ax, ay, float(cc[ay, ax]), float(dbz[ay, ax])))
    return hits


def dealias_velocity(vel: np.ndarray, nyquist: float | None = None) -> np.ndarray:
    """Basic Nyquist dealiasing for radial velocity (fold when |v| > nyquist).

    Missing values stay NaN. A value beyond Nyquist is folded back into the
    ambiguous interval by the standard ±2*Vn adjustment.
    """
    arr = np.asarray(vel, dtype=np.float32).copy()
    if nyquist is None:
        return arr
    try:
        vn = float(nyquist)
    except (TypeError, ValueError):
        return arr
    if not np.isfinite(vn) or vn <= 0:
        return arr
    finite = np.isfinite(arr)
    folded = finite & (np.abs(arr) > vn)
    if not np.any(folded):
        return arr
    # Fold any number of Nyquist intervals back into [-Vn, Vn]. Values already
    # inside the interval (including +/-Vn themselves) are left unchanged.
    wrapped = ((arr[folded] + vn) % (2.0 * vn)) - vn
    arr[folded] = wrapped.astype(np.float32)
    return arr


def derived_product_volume(volume: object, product: object) -> np.ndarray | None:
    """Derive a 2D product grid from a volume when the source lacks that product.

    * REF: composite reflectivity.
    * ET: echo-top height in kft (18 dBZ threshold).
    * VIL: column-integrated liquid water proxy from the dBZ column.
    * CC/ZDR/KDP/VEL/SRV/HC: return the stored product array when available,
      else None (caller shows an explicit product-unavailable state).
    """
    prod = normalize_product(product)
    if prod == RadarProduct.REF:
        comp = getattr(volume, "composite_dbz", None)
        return None if comp is None else np.asarray(comp, dtype=np.float32)
    stored = getattr(volume, f"product_{prod.value.lower()}", None)
    if stored is None:
        stored = getattr(volume, prod.value.lower(), None)
    if stored is not None:
        return np.asarray(stored, dtype=np.float32)
    if prod not in (RadarProduct.ET, RadarProduct.VIL):
        return None
    dbz = getattr(volume, "dbz", None)
    if dbz is None:
        return None
    arr = np.asarray(dbz, dtype=np.float32)
    if arr.ndim != 3:
        return None
    z = getattr(volume, "dz_km", 1.0) or 1.0
    if prod == RadarProduct.ET:
        valid = np.isfinite(arr) & (arr >= 18.0)
        has = np.any(valid, axis=0)
        idx = np.where(valid, np.arange(arr.shape[0])[:, None, None], -1).max(axis=0)
        et_km = float(getattr(volume, "z_min_km", 0.0)) + idx.astype(np.float32) * float(z)
        et_kft = et_km * 3.28084
        return np.where(has, et_kft, np.nan).astype(np.float32)
    if prod == RadarProduct.VIL:
        # Simple VIL proxy (kg/m^2) from reflectivity: sum of 3.44e-6 * Z^1.24 * dz
        z_lin = np.power(10.0, np.clip(np.nan_to_num(arr, nan=-30.0), 0.0, 75.0) / 10.0)
        vil = np.nansum(3.44e-6 * np.power(z_lin, 1.24) * (float(z) * 1000.0), axis=0)
        return np.where(np.any(np.isfinite(arr) & (arr >= 18.0), axis=0), vil, np.nan).astype(np.float32)
    return np.asarray(arr, dtype=np.float32)


def product_legend_entries(product: object = None, accessible: bool = False) -> list[tuple[float, str]]:
    prod = normalize_product(product)
    if prod == RadarProduct.REF:
        return [(float(s), c) for s, c in legend_entries(accessible)]
    if prod in (RadarProduct.VEL, RadarProduct.SRV):
        return [(float(s), c) for s, c in velocity_legend_entries()]
    stops = product_stops(prod)
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    entries: list[tuple[float, str]] = []
    for tick in PRODUCT_LEGEND_TICKS.get(prod.value, ()):
        rgb = tuple(int(np.interp(tick, xs, [s[1][c] for s in stops])) for c in range(3))
        entries.append((float(tick), _hex(rgb)))
    return entries


def product_colorbar_stops(product: object = None) -> list[tuple[float, str]]:
    prod = normalize_product(product)
    if prod == RadarProduct.REF:
        return colorbar_stops_hex()
    if prod in (RadarProduct.VEL, RadarProduct.SRV):
        return velocity_colorbar_stops_hex()
    return [(float(v), _hex(rgb)) for v, rgb in product_stops(prod)]


def product_legend_ticks(product: object = None) -> tuple[float, ...]:
    prod = normalize_product(product)
    if prod == RadarProduct.REF:
        return tuple(float(t) for t in (10, 20, 30, 40, 50, 60, 75))
    if prod in (RadarProduct.VEL, RadarProduct.SRV):
        return tuple(float(t) for t in VELOCITY_LEGEND_TICKS)
    return PRODUCT_LEGEND_TICKS.get(prod.value, ())


__all__ += [
    "PRODUCT_STOPS", "PRODUCT_LEGEND_TICKS", "RF_PURPLE", "TDS_COLOR",
    "TDS_CC_THRESHOLD", "TDS_DBZ_THRESHOLD", "dealias_velocity", "derived_product_volume",
    "locate_tds", "normalize_product", "product_colorbar_stops", "product_legend_entries",
    "product_legend_ticks", "product_stops", "product_to_rgb", "product_to_rgba_image", "tds_mask",
]
