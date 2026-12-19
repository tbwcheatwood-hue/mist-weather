#!/usr/bin/env python3
"""Capture real MIST application screenshots from the running Qt window.

Usage:
    QT_QPA_PLATFORM=xcb .venv/bin/python tools/capture_screenshots.py [--out screenshots] [--skip-live]

Scenes:
  1. Today — sample city, deterministic dry-window answer, two periods highlighted
  2. Radar Room — real KTLX replay with inspected composite value
  3. Radar Room — missing slot + "Why is there a gap here?" answer with citation
  4. Storm Lab — GPU Data View, measured gate inspector
  5. Storm Lab — Cinematic View with illustrative-cloud label
  6. Storm Lab — 2D fallback path
  7. Today — live NWS data for Denver (skipped if the live feeds are unreachable)
  8. Presentation view — controls hidden, mode and provenance kept

The sample/home directory is temporary, so these captures do not modify user data.
For the Storm Lab, the live OpenGL framebuffer (grabFramebuffer) is composited into
the Qt window grab so on-screen paintGL overlays (legend, mode label, compass) are
included in the PNG.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if not os.environ.get("QT_QPA_PLATFORM") and os.environ.get("DISPLAY"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ.pop("MIST_NO_3D", None)

import numpy as np  # noqa: E402
from PySide6.QtCore import QEventLoop, QPoint, QRect, QTimer  # noqa: E402
from PySide6.QtGui import QImage, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from mist_weather.render.gl_volume import VolumeRenderWidget  # noqa: E402
from mist_weather.state import AppState  # noqa: E402
from mist_weather.ui.main_window import MainWindow  # noqa: E402
from mist_weather.ui.theme import apply_theme  # noqa: E402


def wait(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def wait_until(pred, timeout_ms: int = 12000) -> bool:
    end = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < end:
        QApplication.processEvents()
        wait(50)
        if pred():
            return True
    return False


def make_window(app, home: Path, *, offline: bool, place_id: str):
    state = AppState(home=home, offline=offline, place_id=place_id)
    window = MainWindow(state)
    window.resize(1500, 950)
    window.show()
    window.raise_()
    window.activateWindow()
    return state, window


def grab(window, out_dir: Path, name: str, *, settle_ms: int = 350) -> None:
    QApplication.processEvents()
    wait(settle_ms)
    QApplication.processEvents()
    pix = window.grab()
    # window.grab() captures the backing store, not the QOpenGLWidget FBO overlay.
    # Composite the visible GPU framebuffer so the capture matches what is on screen.
    for gl in window.findChildren(VolumeRenderWidget):
        if not gl.isVisible() or gl.width() < 20:
            continue
        try:
            fb = gl.grabFramebuffer()
        except Exception as exc:  # noqa: BLE001
            print(f"  warning: could not grab GL framebuffer ({exc})")
            continue
        if fb.isNull():
            continue
        painter = QPainter(pix)
        if hasattr(fb, "isNull") and fb.isNull():
            continue
        if isinstance(fb, QImage):
            fb = QPixmap.fromImage(fb)
        painter.drawPixmap(QRect(gl.mapTo(window, QPoint(0, 0)), gl.size()), fb)
        painter.end()
    path = out_dir / name
    ok = pix.save(str(path), "PNG")
    print(f"  saved {name} ({pix.width()}x{pix.height()}, {'ok' if ok else 'FAILED'})")
    if not ok:
        raise RuntimeError(f"could not save {path}")


def ask(state, window, question: str, timeout_ms: int = 45000) -> bool:
    window.ai_pane.submit_question(question)
    return wait_until(lambda: not window.ai_pane.busy_row.isVisible(), timeout_ms)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "screenshots"))
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="mist-shots-"))
    app = QApplication(sys.argv[:1])
    apply_theme(app)
    failures: list[str] = []
    try:
        # ---------- sample city, offline, GPU enabled ----------
        state, window = make_window(app, home, offline=True, place_id="sample-cedar-valley")
        if not wait_until(lambda: state.snapshot is not None and not state.weather_loading):
            raise RuntimeError("sample snapshot did not load")
        wait(300)

        # 1. Signature dry-window demo
        print("1. Today dry window")
        if not ask(state, window, "What's the driest two-hour window this afternoon?"):
            failures.append("dry window answer timed out")
        wait(500)
        if state.last_answer:
            print("   headline:", state.last_answer.headline)
            print("   source:", state.last_answer.answer_source)
        grab(window, out, "01-today-dry-window.png")

        # 2. Radar Room replay
        print("2. Radar Room replay")
        window.ai_pane.clear_conversation()
        state.set_workspace("radar")
        state.set_cursor_index(2)  # 20:20:58 UTC
        wait(700)
        vol = state.frame_volume()
        if vol is not None:
            iy, ix = np.unravel_index(int(np.nanargmax(vol.composite_dbz)), vol.composite_dbz.shape)
            lat = vol.lat_min + (iy / (vol.ny - 1)) * (vol.lat_max - vol.lat_min)
            lon = vol.lon_min + (ix / (vol.nx - 1)) * (vol.lon_max - vol.lon_min)
            mv = window.radar.map_view
            pt = mv.latlon_to_screen(lat, lon)
            sample = mv.sample_at_screen(pt.x(), pt.y())
            print("   inspected:", None if sample is None else (round(sample.dbz or float('nan'), 1), sample.quality))
        wait(400)
        grab(window, out, "02-radar-room-replay.png")

        # 3. Missing slot, ask why, click the citation to the next real scan
        print("3. Radar Room missing slot + gap answer")
        window.ai_pane.clear_conversation()
        state.set_cursor_index(1)  # 20:16:43 UTC, explicit gap
        wait(400)
        if not ask(state, window, "Why is there a gap here?"):
            failures.append("gap answer timed out")
        wait(450)
        if state.last_answer:
            print("   headline:", state.last_answer.headline)
            print("   citations:", [(c.action, c.target) for c in state.last_answer.citations])
        grab(window, out, "03-radar-room-gap-answer.png")
        # Exercise the citation handler: jump to the next available scan in Storm Lab.
        next_scan = next((f for f in state.cursor.frames[2:] if not f.missing), None)
        if state.last_answer and next_scan is not None:
            target_cit = next((c for c in state.last_answer.citations
                               if c.action == "select_scan" and c.target == next_scan.frame_id), None)
            if target_cit and window.ai_pane._answer_cards:
                window.ai_pane._answer_cards[-1]._open_citation(target_cit)
                wait(900)
                ok = state.workspace == "storm" and state.cursor.current().frame_id == next_scan.frame_id
                print(f"   citation jump -> workspace={state.workspace}, frame={state.cursor.current().frame_id}, ok={ok}")
                if not ok:
                    failures.append("gap citation did not return to the referenced scan in Storm Lab")
            else:
                failures.append("gap answer did not include a citation to the next scan")
        else:
            failures.append("no next scan for citation test")

        # 4. Storm Lab Data View with a measured gate
        print("4. Storm Lab data view")
        window.ai_pane.clear_conversation()
        state.set_cursor_index(2)
        wait(900)
        sf = window.storm
        gl = sf.gl_widget
        active = sf._active_view()
        print("   renderer:", active.gl_info.get("renderer"), "| fallback:", active is not sf.gl_widget)
        vol = state.frame_volume()
        if vol is not None:
            iz = int(round((3.0 - vol.z_min_km) / vol.dz_km))
            ys, xs = np.indices(vol.dbz.shape[1:])
            lat_grid = vol.lat_min + ys / (vol.ny - 1) * (vol.lat_max - vol.lat_min)
            lon_grid = vol.lon_min + xs / (vol.nx - 1) * (vol.lon_max - vol.lon_min)
            near = (vol.quality[iz] == 1) & (vol.dbz[iz] >= 35)
            d = np.where(near, (lat_grid - 35.3395) ** 2 + (lon_grid + 97.4867) ** 2, 1e9)
            iy, ix = np.unravel_index(int(np.argmin(d)), d.shape)
            lat = float(lat_grid[iy, ix])
            lon = float(lon_grid[iy, ix])
            z = float(vol.z_min_km + iz * vol.dz_km)
            state.set_slice_fraction((lat - vol.lat_min) / (vol.lat_max - vol.lat_min))
            state.set_selection(lat, lon, z)
            wait(700)
            print("   selected:", state.selection)
        grab(window, out, "04-storm-lab-data.png")

        # 5. Cinematic View
        print("5. Storm Lab cinematic view")
        sf.set_cinematic(True)
        wait(700)
        grab(window, out, "05-storm-lab-cinematic.png")

        # 6. 2D fallback
        print("6. Storm Lab 2D fallback")
        sf.set_cinematic(False)
        active = sf._active_view()
        if active is sf.gl_widget:
            sf._force_fallback_view()
        else:
            sf.fallback_widget.set_cinematic(False)
        wait(600)
        grab(window, out, "06-storm-lab-fallback.png")
        if sf._active_view() is not sf.fallback_widget:
            failures.append("2D fallback did not activate")
        window.close()
        wait(200)

        # ---------- live Denver (optional, network) ----------
        if not args.skip_live:
            print("7. Live Denver")
            live_home = home / "live"
            lstate, lwindow = make_window(app, live_home, offline=False, place_id="denver-co")
            ok = wait_until(lambda: lstate.snapshot is not None and not lstate.weather_loading, 30000)
            if ok and lstate.snapshot is not None:
                print(f"   mode={lstate.mode_label()} forecast={lstate.snapshot.forecast_status.state} "
                      f"obs={lstate.snapshot.observation_status.state} alerts={lstate.alerts.state if lstate.alerts else 'none'}")
                wait(500)
                grab(lwindow, out, "07-live-denver-today.png")
                # 8. Presentation view over Storm Lab, still showing mode + provenance.
                lstate.set_workspace("storm")
                lstate.set_cursor_index(2)
                wait(900)
                lstate.set_presentation(True)
                wait(500)
                grab(lwindow, out, "08-presentation-view.png")
            else:
                failures.append("live Denver feed unavailable; live screenshots skipped")
                print("   live feed unavailable; skipped live screenshots")
            lwindow.close()
            wait(200)
    finally:
        try:
            app.quit()
        except Exception:
            pass
        shutil.rmtree(home, ignore_errors=True)

    print("\nDone." + (f" Issues: {failures}" if failures else " All capture checks passed."))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
