"""Synchronized dual-pane helpers for the Radar Room."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ...contracts import SplitPaneState

SPLIT_PRESETS: dict[str, tuple[str, str]] = {
    "REF+SRV": ("REF", "SRV"),
    "CC+ZDR": ("CC", "ZDR"),
    "REF+KDP": ("REF", "KDP"),
}
DEFAULT_PRESET = "REF+SRV"


def sync_bounds(
    bounds: tuple[float, float, float, float] | None,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    """Map shared viewport bounds between panes of different pixel sizes.

    Bounds are ``(lat_min, lon_min, lat_max, lon_max)``. Mapping preserves the
    aspect ratio of the source pane and returns the target lat/lon window.
    """
    if bounds is None:
        return None
    lat0, lon0, lat1, lon1 = (float(v) for v in bounds)
    sw, sh = max(1, int(source_size[0])), max(1, int(source_size[1]))
    tw, th = max(1, int(target_size[0])), max(1, int(target_size[1]))
    if sw == tw and sh == th:
        return (lat0, lon0, lat1, lon1)
    clat, clon = (lat0 + lat1) / 2.0, (lon0 + lon1) / 2.0
    lat_half, lon_half = abs(lat1 - lat0) / 2.0, abs(lon1 - lon0) / 2.0
    sx, sy = tw / sw, th / sh
    lat_half *= sx
    lon_half *= sy
    return (clat - lat_half, clon - lon_half, clat + lat_half, clon + lon_half)


def split_rect(host_width: float, fraction: float = 0.5, gap: float = 0.0) -> tuple[float, float]:
    """Return left-pane width and right-pane start x for a split host."""
    w = max(0.0, float(host_width))
    f = max(0.05, min(0.95, float(fraction)))
    left_w = w * f
    return left_w, left_w + max(0.0, float(gap))


class SplitPaneController(QObject):
    """State holder shared by the canvas and controls for split-screen sync."""

    changed = Signal(object)          # SplitPaneState
    presetApplied = Signal(str, str, str)  # preset, left, right

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pane = SplitPaneState()
        self.left_size: tuple[int, int] = (1, 1)
        self.right_size: tuple[int, int] = (1, 1)

    def set_enabled(self, enabled: bool) -> None:
        self.pane.enabled = bool(enabled)
        self.changed.emit(self.pane)

    def set_products(self, left: str, right: str, preset: str = "custom") -> None:
        self.pane.left_product = str(left or "REF").upper()
        self.pane.right_product = str(right or "SRV").upper()
        self.pane.preset = preset
        self.changed.emit(self.pane)

    def apply_preset(self, name: str) -> tuple[str, str] | None:
        pair = SPLIT_PRESETS.get(str(name))
        if pair is None:
            return None
        self.pane.enabled = True
        self.pane.left_product, self.pane.right_product = pair
        self.pane.preset = str(name)
        self.presetApplied.emit(str(name), pair[0], pair[1])
        self.changed.emit(self.pane)
        return pair

    def set_bounds(self, bounds: tuple[float, float, float, float] | None) -> None:
        self.pane.shared_bounds = None if bounds is None else tuple(float(v) for v in bounds)  # type: ignore[assignment]
        self.changed.emit(self.pane)

    def right_bounds(self) -> tuple[float, float, float, float] | None:
        return sync_bounds(self.pane.shared_bounds, self.left_size, self.right_size)

    def set_crosshair(self, lat: float | None, lon: float | None) -> None:
        self.pane.crosshair_lat = lat
        self.pane.crosshair_lon = lon
        self.changed.emit(self.pane)

    def set_frame_time(self, when) -> None:
        self.pane.active_frame_time = when
        self.changed.emit(self.pane)

    def to_state(self) -> SplitPaneState:
        return self.pane
