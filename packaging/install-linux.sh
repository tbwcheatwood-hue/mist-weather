#!/usr/bin/env bash
# MIST user-level Linux installer. No sudo, no system files, no other apps touched.
#
# Installs into:
#   ${MIST_HOME:-$HOME/.local/share/mist-weather}/
#     app/        copy of the mist_weather package (code + bundled data)
#     venv/       dedicated Python virtual environment (PySide6, numpy, requests)
#     bin/        launcher used by the menu entry and Desktop shortcut
#   ~/.local/bin/mist-weather                       -> convenience symlink
#   ${XDG_DATA_HOME:-$HOME/.local/share}/applications/mist-weather.desktop
#   ${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps/mist-weather.svg
#   ${XDG_DESKTOP_DIR:-$HOME/Desktop}/mist-weather.desktop
#
# The first install needs network access to pip-install the three runtime
# dependencies into the new venv. Weather data is never fetched by the installer.
#
# Usage:
#   ./install-linux.sh                 install or update in place
#   ./install-linux.sh --uninstall     remove code, venv, launcher, menu entry, shortcut, icon
#                                      (cached weather and settings stay)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOME_DIR="${HOME:?HOME must be set}"
DATA_DIR="${MIST_HOME:-$HOME_DIR/.local/share/mist-weather}"
APP_DIR="$DATA_DIR/app"
VENV_DIR="$DATA_DIR/venv"
WRAPPER="$DATA_DIR/bin/mist-weather"
BIN_DIR="$HOME_DIR/.local/bin"
LAUNCHER_LINK="$BIN_DIR/mist-weather"
XDG_DATA="${XDG_DATA_HOME:-$HOME_DIR/.local/share}"
APPS_DIR="$XDG_DATA/applications"
ICON_DIR="$XDG_DATA/icons/hicolor/scalable/apps"
ICON_PATH="$ICON_DIR/mist-weather.svg"
MENU_ENTRY="$APPS_DIR/mist-weather.desktop"
DESKTOP_DIR="${XDG_DESKTOP_DIR:-$HOME_DIR/Desktop}"
DESKTOP_SHORTCUT="$DESKTOP_DIR/mist-weather.desktop"
PYTHON_BIN="${PYTHON:-python3}"
ACTION="install"

for arg in "$@"; do
  case "$arg" in
    --uninstall) ACTION="uninstall" ;;
    -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install-linux.sh: unknown option: $arg" >&2; exit 2 ;;
  esac
done

refresh_caches() {
  if command -v update-desktop-database >/dev/null 2>&1 && [ -d "$APPS_DIR" ]; then
    update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1 && [ -d "$XDG_DATA/icons/hicolor" ]; then
    gtk-update-icon-cache -q -t "$XDG_DATA/icons/hicolor" >/dev/null 2>&1 || true
  fi
}

if [ "$ACTION" = "uninstall" ]; then
  rm -f "$LAUNCHER_LINK" "$MENU_ENTRY" "$DESKTOP_SHORTCUT" "$ICON_PATH" "$WRAPPER"
  rm -rf "$APP_DIR" "$VENV_DIR"
  rmdir "$DATA_DIR/bin" 2>/dev/null || true
  refresh_caches
  echo "Removed MIST code, venv, launcher, menu entry, Desktop shortcut and icon."
  echo "Kept cached weather and settings, if any, in: $DATA_DIR"
  echo "To remove those too: rm -rf \"$DATA_DIR\""
  exit 0
fi

# ---- 1. Check the interpreter -------------------------------------------------
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "install-linux.sh: $PYTHON_BIN not found. Install Python 3.10+ first." >&2
  exit 1
fi
if ! "$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python 3.10+ required, found {sys.version.split()[0]}")
PY
then
  echo "install-linux.sh: Python 3.10 or newer is required." >&2
  exit 1
fi

# ---- 2. Copy the app into its own directory -----------------------------------
mkdir -p "$DATA_DIR" "$APP_DIR"
rm -rf "$APP_DIR/mist_weather"
cp -a "$ROOT/mist_weather" "$APP_DIR/mist_weather"
find "$APP_DIR/mist_weather" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "$APP_DIR/mist_weather" -type f -name "*.pyc" -delete
cp "$ROOT/requirements.txt" "$ROOT/pyproject.toml" "$ROOT/README.md" "$APP_DIR/"

# ---- 3. Dedicated venv with the runtime dependencies --------------------------
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "Creating MIST virtual environment: $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
if ! "$VENV_DIR/bin/python" -c "import PySide6, numpy, requests" >/dev/null 2>&1; then
  echo "Installing runtime dependencies into the MIST venv (network may be used)..."
  "$VENV_DIR/bin/python" -m pip install --disable-pip-version-check -r "$APP_DIR/requirements.txt"
fi

# ---- 4. Launcher wrapper, symlink, icon, menu entry, Desktop shortcut ---------
mkdir -p "$DATA_DIR/bin" "$BIN_DIR" "$APPS_DIR" "$ICON_DIR" "$DESKTOP_DIR"
cat > "$WRAPPER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export MIST_HOME="\${MIST_HOME:-$DATA_DIR}"
export PYTHONPATH="$APP_DIR\${PYTHONPATH:+:\$PYTHONPATH}"
# A neutral working directory keeps a source checkout's mist_weather/ from
# shadowing the installed copy through Python's sys.path[0].
cd "$DATA_DIR"
exec "$VENV_DIR/bin/python" -m mist_weather "\$@"
EOF
chmod 755 "$WRAPPER"
ln -sfn "$WRAPPER" "$LAUNCHER_LINK"

cp "$ROOT/assets/mist-icon.svg" "$ICON_PATH"
chmod 644 "$ICON_PATH"

write_desktop_entry() {
  local target="$1"
  cat > "$target" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=MIST
GenericName=Weather Workstation
Comment=Meteorological Insight and Sky Tracking — forecast, radar and storm lab
Exec="$WRAPPER"
TryExec=$WRAPPER
Icon=mist-weather
Terminal=false
Categories=Science;Education;
Keywords=weather;forecast;radar;storm;NEXRAD;NWS;NOAA;
StartupNotify=true
StartupWMClass=mist-weather
EOF
  chmod 755 "$target"
}
write_desktop_entry "$MENU_ENTRY"
write_desktop_entry "$DESKTOP_SHORTCUT"
if command -v gio >/dev/null 2>&1; then
  gio set "$DESKTOP_SHORTCUT" metadata::trusted true >/dev/null 2>&1 || true
fi
refresh_caches

echo
echo "MIST installed for the current user only."
echo "  launcher : $WRAPPER"
echo "  PATH link: $LAUNCHER_LINK"
echo "  menu     : $MENU_ENTRY"
echo "  shortcut : $DESKTOP_SHORTCUT"
echo "  data dir : $DATA_DIR"
echo "  AI note  : optional; no model is started or downloaded by this installer"
echo
if [ -x "$WRAPPER" ]; then
  echo "Running the installed launcher self-check:"
  MIST_HOME="$DATA_DIR" "$WRAPPER" --check
fi
