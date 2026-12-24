"""Compatibility shim: Radar Room now lives in :mod:`mist_weather.ui.radar`."""
from .radar import *  # noqa: F401,F403
from .radar import (  # noqa: F401
    DbzColorBar, DbzLegend, InspectorPanel, RadarMapView, RadarRoomWorkspace,
    STORM_CENTER, composite_rgba, geometry_to_path, has_polygon_geometry,
    SPLIT_PRESETS, SplitPaneController, RhiWidget, compute_rhi, sync_bounds,
)

try:
    from .radar import __all__ as _pkg_all
    __all__ = list(dict.fromkeys([
        "DbzColorBar", "DbzLegend", "InspectorPanel", "RadarMapView",
        "RadarRoomWorkspace", "STORM_CENTER", "composite_rgba",
        "geometry_to_path", "has_polygon_geometry", "SPLIT_PRESETS",
        "SplitPaneController", "RhiWidget", "compute_rhi", "sync_bounds",
        *_pkg_all,
    ]))
except ImportError:  # pragma: no cover
    __all__ = [
        "DbzColorBar", "DbzLegend", "InspectorPanel", "RadarMapView",
        "RadarRoomWorkspace", "STORM_CENTER", "composite_rgba",
        "geometry_to_path", "has_polygon_geometry", "SPLIT_PRESETS",
        "SplitPaneController", "RhiWidget", "compute_rhi", "sync_bounds",
    ]
