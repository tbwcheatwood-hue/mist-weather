"""Storm Lab viewport helpers shared by the GL renderer and the 2D fallback."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contracts import DerivedVolume, QUALITY_GATE, QUALITY_GRIDDED, QUALITY_NONE
from ..radar.colormap import PRODUCT_VELOCITY, dbz_to_rgb, radar_product, velocity_to_rgb

INK_NAVY = "#08111c"
PANEL_INK = "#0d1927"
AMBER = "#ffc65a"
TEXT = "#f2f6fa"
MUTED = "#8fa4ba"


def clamp_slice_fraction(value: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = 0.5
    if not np.isfinite(v):
        v = 0.5
    return max(0.0, min(1.0, v))


def slice_index(volume: DerivedVolume, fraction: float) -> int:
    frac = clamp_slice_fraction(fraction)
    return int(round(frac * (volume.ny - 1)))


def slice_latitude(volume: DerivedVolume, fraction: float) -> float:
    return volume.lat_min + clamp_slice_fraction(fraction) * (volume.lat_max - volume.lat_min)


def slice_rgba(volume: DerivedVolume, fraction: float, *, cinematic: bool = False) -> np.ndarray:
    """RGBA8 image of the east-west vertical slice: shape (nz, nx, 4).

    Row 0 is the lowest height level (z_min). Unknown space keeps alpha 0.
    """
    iy = slice_index(volume, fraction)
    values = np.asarray(volume.dbz[:, iy, :], dtype=np.float32)
    quality = np.asarray(volume.quality[:, iy, :], dtype=np.uint8)
    # Product-aware colour map: reflectivity in dBZ, base velocity in m/s.
    if radar_product(volume) == PRODUCT_VELOCITY:
        rgb = velocity_to_rgb(values)
        rgba = np.zeros(values.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = rgb
        strength = np.clip(0.55 + np.abs(np.nan_to_num(values, nan=0.0)) / 70.0, 0.55, 1.0)
        alpha = np.where(quality == QUALITY_GATE, 0.94, np.where(quality == QUALITY_GRIDDED, 0.62, 0.0)) * strength
    else:
        rgb = dbz_to_rgb(values, accessible=False)
        rgba = np.zeros(values.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = rgb
        strength = np.clip((np.nan_to_num(values, nan=-30.0) + 5.0) / 18.0, 0.30, 1.0)
        alpha = np.where(quality == QUALITY_GATE, 0.95, np.where(quality == QUALITY_GRIDDED, 0.66, 0.0)) * strength
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    if cinematic:
        # Lift highlights slightly for the illustrative cinematic look. Alpha
        # and therefore the data coverage mask are unchanged.
        rgb = rgba[..., :3].astype(np.float32) * np.array([1.08, 1.02, 0.94], dtype=np.float32)
        rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[quality == QUALITY_NONE, :] = 0
    return np.ascontiguousarray(rgba)


def world_to_data_fracs(volume: DerivedVolume, lat: float, lon: float, z_km: float) -> tuple[float, float, float]:
    """Map data coordinates to box fractions (x east, y up, z north)."""
    x = (float(lon) - volume.lon_min) / (volume.lon_max - volume.lon_min)
    y = (float(z_km) - volume.z_min_km) / (volume.z_max_km - volume.z_min_km)
    z = (float(lat) - volume.lat_min) / (volume.lat_max - volume.lat_min)
    return float(x), float(y), float(z)


def data_fracs_to_latlonz(volume: DerivedVolume, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Map box fractions to (lat, lon, z_km MSL)."""
    lon = volume.lon_min + float(x) * (volume.lon_max - volume.lon_min)
    z_km = volume.z_min_km + float(y) * (volume.z_max_km - volume.z_min_km)
    lat = volume.lat_min + float(z) * (volume.lat_max - volume.lat_min)
    return float(lat), float(lon), float(z_km)


@dataclass
class CameraState:
    azimuth_deg: float = -38.0
    pitch_deg: float = 24.0
    zoom: float = 1.0

    def copy(self) -> "CameraState":
        return CameraState(self.azimuth_deg, self.pitch_deg, self.zoom)


__all__ = [
    "AMBER",
    "CameraState",
    "INK_NAVY",
    "MUTED",
    "PANEL_INK",
    "TEXT",
    "clamp_slice_fraction",
    "data_fracs_to_latlonz",
    "slice_index",
    "slice_latitude",
    "slice_rgba",
    "world_to_data_fracs",
]
