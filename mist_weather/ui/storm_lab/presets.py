"""Camera presets and synthetic-regime helpers for Storm Lab.

Kept free of Qt widgets so tests and tools can import this module without a
display. The heavy lifting for synthetic fixture volumes lives in
:mod:`mist_weather.radar.pack`.
"""
from __future__ import annotations

from typing import Any

CAMERA_PRESETS: tuple[str, ...] = (
    "perspective", "orbit", "north", "overhead", "west", "side",
    "vertical", "vertical_cross_section",
)

RHI_TRANSECT_HINT = (
    "Drag across the 2D Radar Room canvas to define the A→B RHI transect. "
    "Storm Lab syncs the vertical slice plane to the same line."
)

SYNTHETIC_REGIMES: tuple[str, ...] = ("qlcs", "winter")


def build_synthetic_volume(regime: str = "qlcs", *, nx: int = 64, ny: int = 64,
                           nz: int = 24, product: str | None = None) -> Any:
    """Return a lightweight ``DerivedVolume`` for a named storm regime."""
    from ...radar.pack import build_synthetic_volume as _build

    return _build(regime, nx=nx, ny=ny, nz=nz, product=product)


def volume_for_regime(regime: str = "qlcs", *, product: str | None = None) -> Any:
    return build_synthetic_volume(regime, product=product)


__all__ = ["CAMERA_PRESETS", "RHI_TRANSECT_HINT", "SYNTHETIC_REGIMES",
           "build_synthetic_volume", "volume_for_regime"]
