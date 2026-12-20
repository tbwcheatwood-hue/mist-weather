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
    out = np.zeros(arr.shape + (3,), dtype=np.float32)
    for channel in range(3):
        ys = np.array([s[1][channel] for s in stops], dtype=np.float32)
        out[..., channel] = np.interp(np.nan_to_num(arr, nan=-30.0), xs, ys)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[np.isnan(arr)] = 0
    return out


def dbz_alpha_strength(dbz: np.ndarray | float) -> np.ndarray:
    """Smooth 0..1 opacity ramp for a reflectivity value (dark-mode grading)."""
    arr = np.nan_to_num(np.asarray(dbz, dtype=np.float32), nan=-30.0)
    lo, hi = ALPHA_RAMP_DBZ
    t = np.clip((arr - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    # Smoothstep so the outer mist skirts fade in without a hard edge.
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def volume_alpha_strength(dbz: np.ndarray | float) -> np.ndarray:
    """Density profile for the 3D raymarcher (soft skirts, dense cores)."""
    arr = np.nan_to_num(np.asarray(dbz, dtype=np.float32), nan=-30.0)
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
    t = np.clip((np.nan_to_num(dbz, nan=-30.0) - 5.0) / 55.0, 0.0, 1.0)
    strength = np.power(t, 1.55).astype(np.float32)
    alpha = np.zeros(dbz.shape, dtype=np.float32)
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
    strength = np.clip((np.nan_to_num(dbz, nan=-30.0) + 5.0) / 18.0, 0.30, 1.0)
    alpha = np.where(q == QUALITY_GATE, 0.94, np.where(q == QUALITY_GRIDDED, 0.66, 0.0)) * strength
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
    out = np.zeros(arr.shape + (3,), dtype=np.float32)
    filled = np.nan_to_num(arr, nan=0.0)
    for channel in range(3):
        ys = np.array([s[1][channel] for s in VELOCITY_STOPS], dtype=np.float32)
        out[..., channel] = np.interp(filled, xs, ys)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[np.isnan(arr)] = 0
    return out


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
    rgb = velocity_to_rgb(vel)
    rgba = np.zeros(rgb.shape[:-1] + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    q = np.asarray(quality)
    lo, hi = VELOCITY_ALPHA_SCALE
    alpha = np.where(q == QUALITY_GATE, hi, np.where(q == QUALITY_GRIDDED, lo, 0.0))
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
