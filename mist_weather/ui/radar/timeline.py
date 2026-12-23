"""Loop and temporal-blending helpers for the Radar Room timeline."""
from __future__ import annotations

from datetime import datetime
from typing import Sequence

import numpy as np


def loop_indices(count: int, *, step: int = 1) -> list[int]:
    """Return the frame indices of one loop pass (0..count-1)."""
    n = max(0, int(count))
    s = max(1, int(step))
    return list(range(0, n, s))


def next_frame(current: int, count: int, delta: int = 1) -> int:
    if count <= 0:
        return 0
    return max(0, min(count - 1, int(current) + int(delta)))


def temporal_blend(
    frame_a: np.ndarray | None,
    frame_b: np.ndarray | None,
    alpha: float,
) -> np.ndarray | None:
    """Cross-fade two RGBA frames; ``alpha`` 0 = A, 1 = B.

    Missing frames are never interpolated into invented pixels: if one side is
    ``None`` the other side is returned unchanged.
    """
    a = float(max(0.0, min(1.0, alpha)))
    if frame_a is None:
        return None if frame_b is None else np.asarray(frame_b)
    if frame_b is None or a <= 0.0:
        return np.asarray(frame_a)
    if a >= 1.0:
        return np.asarray(frame_b)
    arr_a = np.asarray(frame_a, dtype=np.float32)
    arr_b = np.asarray(frame_b, dtype=np.float32)
    if arr_a.shape != arr_b.shape:
        return np.asarray(frame_a)
    mixed = arr_a * (1.0 - a) + arr_b * a
    if np.issubdtype(np.asarray(frame_a).dtype, np.integer):
        return np.clip(mixed, 0, 255).astype(np.asarray(frame_a).dtype)
    return mixed


def blend_strength(loop_t: float) -> float:
    """Blend weight for fractional loop position ``loop_t`` in 0..1."""
    return max(0.0, min(1.0, float(loop_t)))


def format_frame_label(when: datetime | None, *, fallback: str = "—") -> str:
    if when is None:
        return fallback
    try:
        return when.strftime("%H:%M UTC")
    except Exception:
        return fallback


def frame_ages_seconds(times: Sequence[datetime | None], now: datetime) -> list[float | None]:
    out: list[float | None] = []
    for t in times:
        if t is None:
            out.append(None)
        else:
            try:
                out.append(max(0.0, (now - t).total_seconds()))
            except Exception:
                out.append(None)
    return out
