"""Storm Lab package: backward compatible exports from ui/storm_lab.py."""
from .controls import ArchiveDialog, ColorbarWidget, StormInspector, _ReflowRows, _LiveWorker, _LiveSignals, _ArchiveListWorker, _ArchiveListSignals
from .presets import CAMERA_PRESETS, RHI_TRANSECT_HINT, build_synthetic_volume, volume_for_regime
from .viewport import StormLabWorkspace
from .live_ingest import voxelize_scan, voxelize_radials, crop_volume_to_cells, LiveIngestResult

__all__ = [
    "ArchiveDialog", "ColorbarWidget", "StormInspector", "StormLabWorkspace",
    "_ReflowRows", "_LiveWorker", "_LiveSignals", "_ArchiveListWorker", "_ArchiveListSignals",
    "CAMERA_PRESETS", "RHI_TRANSECT_HINT", "build_synthetic_volume", "volume_for_regime",
    "voxelize_scan", "voxelize_radials", "crop_volume_to_cells", "LiveIngestResult",
]
