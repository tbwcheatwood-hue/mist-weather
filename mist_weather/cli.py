"""Command line entry point for mist-weather."""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _check() -> int:
    from . import APP_LONG_NAME, __version__
    from .providers.cache import default_data_dir
    from .radar.pack import StormPack

    print(f"{APP_LONG_NAME} ({__version__})")
    print(f"python: {platform.python_version()} on {platform.system()} {platform.release()}")
    try:
        import PySide6
        import numpy
        print(f"PySide6: {PySide6.__version__}; numpy: {numpy.__version__}")
    except Exception as exc:  # noqa: BLE001
        print(f"python packages: MISSING ({exc})")
        return 1
    try:
        pack = StormPack()
        present = sum(1 for f in pack.frames if not f.missing)
        gaps = sum(1 for f in pack.frames if f.missing)
        print(f"storm pack: OK · {present} scans + {gaps} explicit gap · {pack.pack_bytes / 1e6:.2f} MB · {pack.pack_dir}")
    except Exception as exc:  # noqa: BLE001
        print(f"storm pack: FAILED ({exc})")
        return 1
    data_dir = default_data_dir()
    print(f"data directory: {data_dir}")
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=4,
            )
            for line in out.stdout.strip().splitlines() or ["(none reported)"]:
                print(f"gpu: {line}")
        except Exception as exc:  # noqa: BLE001
            print(f"gpu: probe failed ({exc})")
    else:
        print("gpu: nvidia-smi not found; the 2D fallback is used if OpenGL 3.3 cannot start")
    for name, url in (
        ("ollama", os.environ.get("MIST_OLLAMA_URL", "http://127.0.0.1:11434") + "/api/tags"),
        ("lmstudio", os.environ.get("MIST_LMSTUDIO_URL", "http://127.0.0.1:1234/v1") + "/models"),
    ):
        try:
            import requests
            r = requests.get(url, timeout=1.5)
            try:
                print(f"local AI {name}: {'reachable' if r.ok else 'not ready (HTTP %s)' % r.status_code}")
            finally:
                close = getattr(r, "close", None)
                if callable(close):
                    close()
        except Exception:
            print(f"local AI {name}: not running (optional)")
    print("display: " + ("available" if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.environ.get("QT_QPA_PLATFORM") else "not set (GUI needs a display)"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    ap = argparse.ArgumentParser(
        prog="mist-weather",
        description="MIST — Meteorological Insight and Sky Tracking. Native weather workstation, storm lab and local AI guide.",
    )
    ap.add_argument("--version", action="version", version=f"mist-weather {__version__}")
    ap.add_argument("--offline", action="store_true", help="use cached weather only; storm replay always works offline")
    ap.add_argument("--place", metavar="PLACE_ID", help="start at a saved/built-in place ID, e.g. denver-co")
    ap.add_argument("--location", metavar="QUERY", help='search live geocoding at startup: US ZIP, "City, ST", or "lat, lon"')
    ap.add_argument("--demo", "--replay", dest="replay", action="store_true",
                    help="explicit non-live REPLAY MODE using the labelled sample city/historical pack")
    ap.add_argument("--minimized", action="store_true", help="start minimized (to the system tray when available)")
    ap.add_argument("--home", metavar="DIR", help="override the data directory (default: ~/.local/share/mist-weather or MIST_HOME)")
    ap.add_argument("--no-3d", action="store_true", help="force the 2D vertical-slice fallback in Storm Lab")
    ap.add_argument("--smoke", action="store_true", help="open the window, wait briefly for data, then exit 0")
    ap.add_argument("--check", action="store_true", help="print environment, pack and optional local model status, then exit")
    ap.add_argument("--mcp", action="store_true",
                    help="run the opt-in read-only MCP server (stdio by default; uses config transport)")
    ap.add_argument("--mcp-http", action="store_true",
                    help="run the opt-in read-only MCP server on the loopback HTTP address from config")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.home and not os.environ.get("MIST_HOME"):
        os.environ["MIST_HOME"] = str(Path(args.home).expanduser())
    if args.check:
        return _check()
    if args.mcp or args.mcp_http:
        from .ai.mcp_server import run_http_from_config, run_stdio_from_config

        if args.mcp_http:
            return run_http_from_config(offline=True if args.offline else None)
        from .config import load_config

        cfg = load_config()
        if cfg.mcp_transport == "http":
            return run_http_from_config(offline=True if args.offline else None)
        return run_stdio_from_config(offline=True if args.offline else None)
    if args.no_3d:
        os.environ["MIST_NO_3D"] = "1"
    from .ui.app import run_gui

    return run_gui(
        offline=True if args.offline else None,
        place_id=args.place,
        home=args.home,
        smoke=args.smoke,
        replay=bool(args.replay),
        location_query=args.location,
        minimized=bool(args.minimized),
    )


if __name__ == "__main__":
    raise SystemExit(main())
