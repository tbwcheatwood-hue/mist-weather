"""QApplication bootstrap for the MIST native desktop shell."""
from __future__ import annotations

import inspect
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


def _make_state(state_cls, *, home=None, offline=None, place_id=None, replay=False):
    """Construct AppState while tolerating older/newer keyword sets."""
    if replay and not place_id:
        place_id = "sample-cedar-valley"
    wanted = {"home": home, "offline": offline, "place_id": place_id}
    try:
        params = inspect.signature(state_cls).parameters
    except (TypeError, ValueError):
        params = {}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        kwargs = wanted
    else:
        kwargs = {k: v for k, v in wanted.items() if k in params}
    return state_cls(**kwargs)


def _resolve_location(state, query: str):
    """Resolve a CLI --location query via the keyless geocoder.

    Returns a human-readable error string on failure, or an empty string on
    success. Never falls back to fixture/sample data for a live location.
    """
    query = (query or "").strip()
    if not query:
        return ""
    cached = getattr(state, "cache", None)
    try:
        from ..providers import places as places_mod
    except Exception as exc:  # noqa: BLE001
        return f"location search unavailable ({exc})"
    fn = getattr(places_mod, "geocode_place", None)
    results = []
    try:
        if callable(fn):
            loc = fn(query, cache=cached)
            results = [loc] if loc is not None else []
        else:
            search = getattr(places_mod, "search_places", None)
            if callable(search):
                try:
                    results = list(search(query, cache=cached) or [])
                except TypeError:
                    results = list(search(query) or [])
    except Exception as exc:  # noqa: BLE001
        return f"could not find “{query}”: {exc}"
    if not results:
        return f"no location matched “{query}” (offline or unknown place)"
    loc = results[0]
    lid = getattr(loc, "id", "")
    add = getattr(state, "add_saved_location", None)
    added = loc
    if callable(add):
        try:
            res = add(loc)
            if res is not None:
                added = res
            lid = getattr(added, "id", lid)
        except Exception:
            added = loc
    switch = getattr(state, "switch_location", None)
    if callable(switch) and lid:
        try:
            switch(lid)
            return ""
        except Exception:
            pass
    load = getattr(state, "load_place", None)
    to_place = getattr(added, "to_place", None)
    if callable(load):
        try:
            load(to_place() if callable(to_place) else added)
            return ""
        except Exception as exc:  # noqa: BLE001
            return f"could not switch to {query}: {exc}"
    return f"state cannot load “{query}”"


def run_gui(*, offline: bool | None = None, place_id: str | None = None,
            home: str | Path | None = None, smoke: bool = False,
            replay: bool = False, location_query: str | None = None,
            minimized: bool = False, state_factory=None) -> int:
    configure_qt_platform()
    if (sys.platform.startswith("linux") and not os.environ.get("QT_QPA_PLATFORM")
            and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
        print("MIST: no graphical display is available. Run on a desktop session, or use --check / --help.",
              file=sys.stderr)
        return 1
    from PySide6.QtCore import QTimer, Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from ..contracts import AppMode
    from ..state import AppState
    from .main_window import MainWindow
    from .theme import apply_theme

    # HiDPI-safe setup: pass through fractional scale factors and keep pixmaps
    # crisp on 1080p/1440p/4K displays. Qt 6 enables scaling by default.
    try:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except Exception:  # pragma: no cover - older Qt/platform plugins
        pass
    try:
        attr = getattr(getattr(Qt, "ApplicationAttribute", Qt), "AA_UseHighDpiPixmaps", None)
        if attr is not None:
            QApplication.setAttribute(attr, True)
    except Exception:  # pragma: no cover
        pass
    app = QApplication.instance() or QApplication(sys.argv[:1])
    try:
        app.setAttribute(Qt.WidgetAttribute.WA_UseHighDpiPixmaps, True)
        app.setAttribute(Qt.WidgetAttribute.AA_UseHighDpiPixmaps, True)
    except Exception:  # pragma: no cover
        pass
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(f"{APP_NAME} — {APP_LONG_NAME}")
    app.setOrganizationName("MIST")
    app.setApplicationVersion(__version__)
    try:
        app.setDesktopFileName("mist-weather")
    except Exception:  # pragma: no cover - platform plugin differences
        pass
    apply_theme(app)

    if state_factory is not None:
        try:
            state = state_factory(home=home, offline=offline, place_id=place_id)
        except TypeError:
            state = state_factory()
    else:
        state = _make_state(AppState, home=home, offline=offline, place_id=place_id, replay=replay)
    if replay:
        set_mode = getattr(state, "set_app_mode", None)
        if callable(set_mode):
            try:
                set_mode(AppMode.REPLAY)
            except Exception:
                pass
        # Ensure a replay session always has the explicitly labelled sample location.
        if getattr(getattr(state, "place", None), "id", "") != "sample-cedar-valley":
            try:
                from ..providers.places import SAMPLE_PLACE
                load = getattr(state, "load_place", None)
                if callable(load):
                    load(SAMPLE_PLACE)
            except Exception:
                pass
    if location_query:
        err = _resolve_location(state, location_query)
        if err:
            print(f"MIST: {err}", file=sys.stderr)

    window = MainWindow(state)
    size_env = os.environ.get("MIST_WINDOW_SIZE", "").lower()
    if "x" in size_env:
        try:
            w, h = (int(v) for v in size_env.split("x", 1))
            window.resize(w, h)
        except ValueError:
            pass
    window.show()
    if minimized:
        if getattr(window, "tray_icon", None) is not None:
            window.hide()
        else:
            window.showMinimized()
    else:
        window.raise_()
        window.activateWindow()

    if smoke:
        def finish() -> None:
            place = getattr(state, "place", None)
            print(f"MIST_smoke=ok place={getattr(place, 'id', 'none')} snapshot={'yes' if state.snapshot is not None else 'no'} "
                  f"alerts={state.alerts.state if state.alerts else 'none'} cursor={state.cursor.index}")
            # Exercise the real window shutdown path (stops timers, saves state,
            # and does not hide to tray when close-to-tray is enabled).
            window._force_quit = True
            window.close()
            app.quit()
        try:
            delay = max(200, int(os.environ.get("MIST_SMOKE_MS", "3500")))
        except ValueError:
            delay = 3500
        QTimer.singleShot(delay, finish)

    rc = app.exec()
    state.set_playing(False)
    return int(rc)
