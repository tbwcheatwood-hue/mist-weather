"""QApplication bootstrap for the MIST native desktop shell."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .. import APP_LONG_NAME, APP_NAME, __version__


def configure_qt_platform() -> None:
    """Prefer XWayland on Wayland hosts so the OpenGL 3.3 viewport can start.

    Respects an explicit QT_QPA_PLATFORM. The 2D fallback still works if OpenGL
    is unavailable for any other reason.
    """
    if os.environ.get("QT_QPA_PLATFORM"):
        return
    if sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"


def run_gui(*, offline: bool | None = None, place_id: str | None = None,
            home: str | Path | None = None, smoke: bool = False) -> int:
    configure_qt_platform()
    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from ..state import AppState
    from .main_window import MainWindow
    from .theme import apply_theme

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(f"{APP_NAME} — {APP_LONG_NAME}")
    app.setOrganizationName("MIST")
    app.setApplicationVersion(__version__)
    try:
        app.setDesktopFileName("mist-weather")
    except Exception:  # pragma: no cover - platform plugin differences
        pass
    apply_theme(app)

    state = AppState(home=home, offline=offline, place_id=place_id)
    window = MainWindow(state)
    size_env = os.environ.get("MIST_WINDOW_SIZE", "").lower()
    if "x" in size_env:
        try:
            w, h = (int(v) for v in size_env.split("x", 1))
            window.resize(w, h)
        except ValueError:
            pass
    window.show()
    window.raise_()
    window.activateWindow()

    if smoke:
        def finish() -> None:
            print(f"MIST_smoke=ok place={state.place.id} snapshot={'yes' if state.snapshot is not None else 'no'} "
                  f"alerts={state.alerts.state if state.alerts else 'none'} cursor={state.cursor.index}")
            app.quit()
        QTimer.singleShot(3500, finish)

    rc = app.exec()
    state.set_playing(False)
    return int(rc)
