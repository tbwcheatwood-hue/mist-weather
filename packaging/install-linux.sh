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
# dependencies into the new venv (or uses `uv` when the system Python has no
# venv/ensurepip support). Weather data is never fetched by the installer.
#
# Usage:
#   ./install-linux.sh                 install or update in place
#   ./install-linux.sh --check-deps    only check Python venv and Qt X11 libraries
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
CHECK_ONLY=0

# Qt's xcb platform plugin needs these shared libraries at runtime.
X11_LIBS=(
  "libxcb-cursor.so.0:libxcb-cursor0"
  "libxcb-icccm.so.4:libxcb-icccm4"
  "libxcb-image.so.0:libxcb-image0"
  "libxcb-keysyms.so.1:libxcb-keysyms1"
  "libxcb-render-util.so.0:libxcb-render-util0"
  "libxkbcommon-x11.so.0:libxkbcommon-x11-0"
)

for arg in "$@"; do
  case "$arg" in
    --uninstall) ACTION="uninstall" ;;
    --check-deps) CHECK_ONLY=1 ;;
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

has_lib() {
  local soname="$1"
  if command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q "[[:space:]]${soname}[[:space:]]"; then
    return 0
  fi
  # Fallback when ldconfig is unavailable: look in the common library dirs.
  local dir
  for dir in /lib /usr/lib /lib64 /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu; do
    [ -e "$dir/$soname" ] && return 0
  done
  return 1
}

missing_pkgs=()
missing_libs=()
check_x11_libs() {
  missing_pkgs=()
  missing_libs=()
  local entry soname pkg
  for entry in "${X11_LIBS[@]}"; do
    soname="${entry%%:*}"
    pkg="${entry##*:}"
    if ! has_lib "$soname"; then
      missing_pkgs+=("$pkg")
      missing_libs+=("$soname")
    fi
  done
}

report_x11_libs() {
  check_x11_libs
  if [ "${#missing_pkgs[@]}" -eq 0 ]; then
    echo "X11 libraries for the MIST window (Qt xcb): OK"
    return 0
  fi
  echo "Missing X11 libraries needed to open the MIST window:" >&2
  local i
  for i in "${!missing_libs[@]}"; do
    echo "  - ${missing_libs[$i]}  (package ${missing_pkgs[$i]})" >&2
  done
  echo "Install them once with:" >&2
  echo "  sudo apt install ${missing_pkgs[*]}" >&2
  echo "(On Fedora use 'sudo dnf install' with the same library package names; on Arch use 'sudo pacman -S' with xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil libxkbcommon-x11.)" >&2
  return 1
}

# ---- Python venv capability check ---------------------------------------------
python_version_string() {
  "$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo ""
}

venv_has_pip() {
  [ -x "$1/bin/python" ] && "$1/bin/python" -m pip --version >/dev/null 2>&1
}

venv_can_work() {
  # Returns 0 if this Python can create a venv with pip, directly or via uv.
  local probe
  probe="$(mktemp -d "${TMPDIR:-/tmp}/mist-venv-probe.XXXXXX")" || return 1
  local ok=1
  if "$PYTHON_BIN" -m venv "$probe/v" >/dev/null 2>&1 && venv_has_pip "$probe/v"; then
    ok=0
  elif command -v uv >/dev/null 2>&1; then
    if uv venv --python "$(readlink -f "$(command -v "$PYTHON_BIN")")" --seed "$probe/u" >/dev/null 2>&1 && venv_has_pip "$probe/u"; then
      ok=0
    fi
  fi
  rm -rf "$probe"
  return $ok
}

report_python_venv() {
  local ver
  ver="$(python_version_string)"
  if venv_can_work; then
    echo "Python venv support (python $ver): OK"
    return 0
  fi
  echo "This Python ($ver) cannot create a virtual environment with pip." >&2
  echo "It is missing the 'venv/ensurepip' module (python${ver}-venv)." >&2
  echo "Fix one of these ways:" >&2
  echo "  sudo apt install python${ver}-venv          # Debian/Ubuntu" >&2
  echo "  or install 'uv' (https://docs.astral.sh/uv/) and run this script again." >&2
  return 1
}

create_venv() {
  local py_real
  py_real="$(readlink -f "$(command -v "$PYTHON_BIN")" 2>/dev/null || command -v "$PYTHON_BIN")"
  echo "Creating MIST virtual environment: $VENV_DIR"
  rm -rf "$VENV_DIR"
  if "$PYTHON_BIN" -m venv "$VENV_DIR" >/dev/null 2>&1 && venv_has_pip "$VENV_DIR"; then
    return 0
  fi
  rm -rf "$VENV_DIR"
  if command -v uv >/dev/null 2>&1; then
    echo "System Python has no venv/ensurepip support; using uv instead."
    if uv venv --python "$py_real" --seed "$VENV_DIR"; then
      if venv_has_pip "$VENV_DIR"; then
        return 0
      fi
    fi
    rm -rf "$VENV_DIR"
  fi
  local ver
  ver="$(python_version_string)"
  echo "install-linux.sh: could not create the MIST virtual environment." >&2
  echo "Python $ver cannot use 'venv' on this system." >&2
  echo "Install one of these and run the script again:" >&2
  echo "  sudo apt install python${ver}-venv" >&2
  echo "  or install 'uv' (https://docs.astral.sh/uv/)" >&2
  return 1
}

install_deps() {
  local req="$APP_DIR/requirements.txt"
  echo "Installing runtime dependencies into the MIST venv (network may be used)..."
  if venv_has_pip "$VENV_DIR"; then
    "$VENV_DIR/bin/python" -m pip install --disable-pip-version-check -r "$req" && return 0
  fi
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_DIR/bin/python" -r "$req" && return 0
  fi
  echo "install-linux.sh: could not install the MIST runtime dependencies (no working pip in $VENV_DIR)." >&2
  return 1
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

if [ "$CHECK_ONLY" -eq 1 ]; then
  status=0
  if command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    report_python_venv || status=1
  else
    echo "install-linux.sh: $PYTHON_BIN not found. Install Python 3.10+ first." >&2
    status=1
  fi
  report_x11_libs || status=1
  exit "$status"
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

echo "Checking Python venv support and Qt X11 libraries..."
env_status=0
report_python_venv || env_status=1
report_x11_libs || env_status=1
if [ "$env_status" -ne 0 ]; then
  echo
  echo "Some requirements are missing. Fix them as shown above, then run this installer again." >&2
  exit 3
fi

# ---- 2. Copy the app into its own directory -----------------------------------
mkdir -p "$DATA_DIR" "$APP_DIR"
rm -rf "$APP_DIR/mist_weather"
cp -a "$ROOT/mist_weather" "$APP_DIR/mist_weather"
find "$APP_DIR/mist_weather" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "$APP_DIR/mist_weather" -type f -name "*.pyc" -delete
cp "$ROOT/requirements.txt" "$ROOT/pyproject.toml" "$ROOT/README.md" "$APP_DIR/"

# ---- 3. Dedicated venv with the runtime dependencies --------------------------
if [ ! -x "$VENV_DIR/bin/python" ] || ! venv_has_pip "$VENV_DIR"; then
  create_venv
fi
if ! "$VENV_DIR/bin/python" -c "import PySide6, numpy, requests" >/dev/null 2>&1; then
  install_deps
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

self_check_ok=1
if [ -x "$WRAPPER" ]; then
  echo "Running the installed launcher self-check:"
  if ! MIST_HOME="$DATA_DIR" "$WRAPPER" --check; then
    self_check_ok=0
    echo "Launcher self-check failed. The installed launcher is: $WRAPPER" >&2
    echo "Re-run this installer after fixing the error above." >&2
  fi
fi

if [ "$self_check_ok" -ne 1 ]; then
  exit 1
fi
