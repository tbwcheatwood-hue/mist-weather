#!/usr/bin/env python3
"""Measure the real Storm Lab GL viewport on the fixed offline storm pack.

Example:
    QT_QPA_PLATFORM=xcb DISPLAY=:0 .venv/bin/python tools/profile_storm.py --frames 30 --width 1920 --height 1080

Reports the actual OpenGL adapter, resolution, time to first frame, paint times,
peak VRAM attributed to this process (if nvidia-smi lists it), and cache sizes.
It does not claim RTX 5060 Ti or 4K performance: run it on the target machine.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# QOpenGLWidget works on this host through XWayland/xcb. Respect an explicit
# platform if the caller sets one.
if not os.environ.get("QT_QPA_PLATFORM") and os.environ.get("DISPLAY"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtGui import QSurfaceFormat  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from mist_weather.radar.pack import StormPack  # noqa: E402
from mist_weather.render.gl_volume import VolumeRenderWidget  # noqa: E402

FRAME_ID = "KTLX-20130520-202058"


def _wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def _vram_for_pid(pid: int) -> tuple[float | None, str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        ).stdout
    except Exception as exc:  # noqa: BLE001
        return None, f"nvidia-smi unavailable: {exc}"
    for line in out.splitlines():
        m = re.match(r"^\s*(\d+),\s*(.*),\s*(\d+)\s*$", line)
        if m and int(m.group(1)) == pid:
            return float(m.group(3)), "nvidia-smi used_memory for this process"
    return None, "nvidia-smi does not attribute memory to this graphics process"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--frame-id", default=FRAME_ID)
    ap.add_argument("--json", default="")
    ap.add_argument("--keep-png", default="")
    args = ap.parse_args()

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(0)
    QSurfaceFormat.setDefaultFormat(fmt)

    pack = StormPack(max_cached=4)
    volume = pack.load_frame(args.frame_id)
    if volume is None:
        print(json.dumps({"error": f"frame {args.frame_id} missing from pack"}))
        return 2

    app = QApplication(["mist-storm-profile"])
    from PySide6.QtCore import Qt

    w = VolumeRenderWidget()
    # A frameless window avoids the desktop work area clamping a 1080-pixel
    # viewport on a 1080-pixel display; the measured size is read back below.
    w.setWindowFlags(Qt.FramelessWindowHint)
    w.resize(args.width, args.height)
    failures: list[str] = []
    painted: list[float] = []
    painted_at: list[float] = []
    w.rendererFailed.connect(failures.append)

    def on_frame(ms: float) -> None:
        painted.append(float(ms))
        painted_at.append(time.perf_counter())

    w.frameRendered.connect(on_frame)
    w.show()
    _wait(350)
    if failures:
        print(json.dumps({"error": "GPU renderer unavailable", "detail": failures[0]}))
        return 2

    # Blank frames may already have been painted before a volume exists. Only
    # frames after set_volume count toward time-to-first-frame and steady state.
    prior_count = len(painted)
    vram_samples: list[float] = []
    vram_note = ""
    pid = os.getpid()
    t_set = time.perf_counter()
    w.set_volume(volume)
    deadline = time.monotonic() + 8.0
    while (len(painted) <= prior_count or w.first_frame_ms is None) and time.monotonic() < deadline:
        app.processEvents()
        _wait(10)
    if len(painted) <= prior_count or w.first_frame_ms is None:
        print(json.dumps({"error": "no volume frame was painted within 8 s", "failures": failures}))
        return 2
    first_wall_ms = (time.perf_counter() - t_set) * 1000.0
    first_widget_ms = float(w.first_frame_ms)
    if not vram_samples:
        v, note = _vram_for_pid(pid)
        vram_note = note
        if v is not None:
            vram_samples.append(v)
    if args.keep_png:
        Path(args.keep_png).parent.mkdir(parents=True, exist_ok=True)
        w.grabFramebuffer().save(args.keep_png)

    # Spin the real paint loop for N frames. Each iteration requests one repaint
    # and waits for frameRendered; wall intervals and paint times are recorded.
    steady_ms: list[float] = []
    steady_wall_ms: list[float] = []
    previous_count = len(painted)
    for i in range(max(0, args.frames)):
        last_t = painted_at[-1]
        w.update()
        deadline = time.monotonic() + 3.0
        while len(painted) == previous_count and time.monotonic() < deadline:
            app.processEvents()
            _wait(1)
        if len(painted) == previous_count:
            break
        previous_count = len(painted)
        steady_ms.append(painted[-1])
        steady_wall_ms.append((painted_at[-1] - last_t) * 1000.0)
        if i % 8 == 0:
            v, note = _vram_for_pid(pid)
            vram_note = note
            if v is not None:
                vram_samples.append(v)

    def stats(values: list[float]) -> dict:
        if not values:
            return {"min": None, "median": None, "p95": None, "max": None, "mean": None}
        ordered = sorted(values)
        p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
        return {
            "min": round(min(values), 3),
            "median": round(statistics.median(values), 3),
            "p95": round(p95, 3),
            "max": round(max(values), 3),
            "mean": round(statistics.fmean(values), 3),
        }

    if not vram_samples:
        v, note = _vram_for_pid(pid)
        vram_note = note
        if v is not None:
            vram_samples.append(v)

    peak_vram = max(vram_samples) if vram_samples else None
    result = {
        "tool": "tools/profile_storm.py",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frame_id": args.frame_id,
        "event": pack.event.get("title", ""),
        "resolution": f"{w.width()}x{w.height()}",
        "logical_size": [w.width(), w.height()],
        "device_pixel_ratio": float(w.devicePixelRatioF()),
        "qt_platform": app.platformName(),
        "gl": w.gl_info,
        "time_to_first_frame_ms": {
            "widget_measured_from_set_volume": round(first_widget_ms, 3),
            "wall_measured_by_profiler": round(first_wall_ms, 3),
        },
        "paint_time_ms": stats(steady_ms),
        "wall_interval_ms": stats(steady_wall_ms),
        "frames_rendered": len(painted),
        "steady_frames_measured": len(steady_ms),
        "peak_vram_mb": peak_vram,
        "vram_samples_mb": vram_samples,
        "vram_note": vram_note or (
            "not measured: nvidia-smi did not return memory for this process"
            if peak_vram is None else "nvidia-smi used_memory for this process"
        ),
        "pack_bytes": pack.pack_bytes,
        "pack_disk_bytes": pack.disk_usage_bytes(),
        "loaded_frame_cache_bytes": int(pack.peak_cached_bytes),
        "packed_texture_source_bytes": int(w._rgba_volume.nbytes if w._rgba_volume is not None else 0),
        "notes": [
            "paint_time_ms is CPU time spent inside paintGL including texture upload and the QPainter overlay; GPU completion is asynchronous.",
            "wall_interval_ms includes the event-loop wait (1 ms poll) and repaint scheduling, so it is not a pure frame rate.",
            "VRAM is only reported when nvidia-smi lists this process; otherwise it is explicitly null.",
            "This run used the adapter above, not an RTX 5060 Ti, and resolution is not 4K unless requested.",
        ],
        "failures": failures,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    w.close()
    w.deleteLater()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
