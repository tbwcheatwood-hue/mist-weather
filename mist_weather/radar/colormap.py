"""Reflectivity colour scale, in dBZ. Used by 2D maps, the GL volume and legends."""
from __future__ import annotations

import numpy as np

from ..contracts import QUALITY_GATE, QUALITY_GRIDDED

# (dBZ, (R, G, B)) stops. Low values are deep blue; severe cores run to magenta.
DBZ_STOPS: list[tuple[float, tuple[int, int, int]]] = [
    (-30.0, (10, 18, 40)),
    (-10.0, (20, 40, 90)),
    (0.0, (22, 85, 150)),
    (10.0, (0, 150, 205)),
    (20.0, (0, 172, 130)),
    (30.0, (80, 195, 70)),
    (40.0, (244, 222, 50)),
    (50.0, (250, 140, 25)),
    (60.0, (235, 48, 40)),
    (70.0, (190, 40, 150)),
    (80.0, (246, 165, 240)),
]

LEGEND_STEPS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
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


def dbz_to_rgba_volume(dbz: np.ndarray, quality: np.ndarray, accessible: bool = False) -> np.ndarray:
    """RGBA8 volume for the GL ray marcher. Alpha 0 = unknown space."""
    rgb = dbz_to_rgb(dbz, accessible=accessible)
    rgba = np.zeros(rgb.shape[:3] + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    q = np.asarray(quality)
    strength = np.clip((np.nan_to_num(dbz, nan=-30.0) + 5.0) / 22.0, 0.16, 1.0)
    alpha = np.zeros(dbz.shape, dtype=np.float32)
    gate = q == QUALITY_GATE
    gridded = q == QUALITY_GRIDDED
    alpha[gate] = (0.88 * strength)[gate]
    alpha[gridded] = (0.58 * strength)[gridded]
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
