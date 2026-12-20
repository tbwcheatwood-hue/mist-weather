#!/usr/bin/env bash
# Build a one-file, offline-installable MIST package for Debian/Ubuntu:
#   dist/mist-weather_<version>_amd64.deb
#
# The package bundles the app code, the launcher, the desktop entry, the icon
# and all Python wheels. Its postinst step creates a private virtual
# environment under /opt/mist-weather/venv and installs the wheels without
# network access. System libraries (Python venv support, Qt X11 libraries) are
# declared as package dependencies so `apt install ./mist-weather_*.deb`
# resolves them.
#
# Requirements on the build machine: dpkg-deb, network access on the first
# build to download the wheels into dist/wheelhouse (re-used afterwards).
# No sudo is used.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
WHEELHOUSE="$DIST/wheelhouse"
WORK="$DIST/build"
DEB_ARCH="amd64"
PKG_DIR_NAME="mist-weather"

VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$ROOT/pyproject.toml" | head -n 1)"
if [ -z "$VERSION" ]; then
  echo "build_release.sh: could not read version from pyproject.toml" >&2
  exit 1
fi

PYTHON_BIN="${MIST_PYTHON:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi
if ! "$PYTHON_BIN" -m pip --version >/dev/null 2>&1; then
  echo "build_release.sh: $PYTHON_BIN has no pip. Run ./setup-dev.sh first or set MIST_PYTHON." >&2
  exit 1
fi
PYVER="$("$PYTHON_BIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"

echo "Building MIST $VERSION ($DEB_ARCH, Python $PYVER wheels) into $DIST"

mkdir -p "$WHEELHOUSE"
echo "Fetching Python wheels into dist/wheelhouse (cached)..."
"$PYTHON_BIN" -m pip download --disable-pip-version-check --only-binary=:all: \
  -r "$ROOT/requirements.txt" -d "$WHEELHOUSE" >/dev/null

STAGE="$WORK/${PKG_DIR_NAME}_${VERSION}_${DEB_ARCH}"
APPDIR="$STAGE/opt/mist-weather/app"
rm -rf "$STAGE"
mkdir -p "$STAGE/DEBIAN" \
  "$APPDIR" \
  "$STAGE/opt/mist-weather/wheels" \
  "$STAGE/usr/bin" \
  "$STAGE/usr/share/applications" \
  "$STAGE/usr/share/icons/hicolor/scalable/apps"

# ---- app code + bundled data ---------------------------------------------------
cp -a "$ROOT/mist_weather" "$APPDIR/mist_weather"
find "$APPDIR/mist_weather" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "$APPDIR/mist_weather" -type f -name "*.pyc" -delete
cp "$ROOT/requirements.txt" "$ROOT/pyproject.toml" "$ROOT/README.md" "$APPDIR/"
cp "$ROOT/THIRD_PARTY_NOTICES.md" "$APPDIR/" 2>/dev/null || true

# ---- bundled wheels -------------------------------------------------------------
cp "$WHEELHOUSE"/*.whl "$STAGE/opt/mist-weather/wheels/"

# ---- launcher -------------------------------------------------------------------
cat > "$STAGE/usr/bin/mist-weather" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
APP_DIR="${MIST_APP_DIR:-/opt/mist-weather/app}"
VENV_DIR="${MIST_VENV_DIR:-/opt/mist-weather/venv}"
export MIST_HOME="${MIST_HOME:-$HOME/.local/share/mist-weather}"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "mist-weather: virtual environment not found at $VENV_DIR." >&2
  echo "Reinstall the package (sudo apt install --reinstall mist-weather) to repair it." >&2
  exit 1
fi
export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$MIST_HOME"
cd "$MIST_HOME"
exec "$VENV_DIR/bin/python" -m mist_weather "$@"
EOF
chmod 755 "$STAGE/usr/bin/mist-weather"

# ---- desktop entry + icon -------------------------------------------------------
cat > "$STAGE/usr/share/applications/mist-weather.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Version=1.0
Name=MIST
GenericName=Weather Workstation
Comment=Meteorological Insight and Sky Tracking — forecast, radar and storm lab
Exec="/usr/bin/mist-weather"
TryExec=/usr/bin/mist-weather
Icon=mist-weather
Terminal=false
Categories=Science;Education;
Keywords=weather;forecast;radar;storm;NEXRAD;NWS;NOAA;
StartupNotify=true
StartupWMClass=mist-weather
EOF
chmod 644 "$STAGE/usr/share/applications/mist-weather.desktop"
cp "$ROOT/assets/mist-icon.svg" "$STAGE/usr/share/icons/hicolor/scalable/apps/mist-weather.svg"
chmod 644 "$STAGE/usr/share/icons/hicolor/scalable/apps/mist-weather.svg"

# ---- control + maintainer scripts ----------------------------------------------
INSTALLED_SIZE="$(du -sk "$STAGE/opt" "$STAGE/usr" | awk '{s+=$1} END {print s}')"
cat > "$STAGE/DEBIAN/control" <<EOF
Package: mist-weather
Version: $VERSION
Section: science
Priority: optional
Architecture: $DEB_ARCH
Depends: python3 (>= $PYVER), python3 (<< $((${PYVER%%.*}+1))), python3-venv, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-render-util0, libxkbcommon-x11-0, libgl1, libegl1
Recommends: desktop-file-utils, hicolor-icon-theme
Installed-Size: $INSTALLED_SIZE
Maintainer: MIST contributors <mist-weather@users.noreply.github.com>
Description: MIST — Meteorological Insight and Sky Tracking
 Native Linux weather workstation built with PySide6, NumPy and OpenGL:
 current conditions, live radar, real NEXRAD storm lab and an optional
 local AI weather desk. Installs a private Python environment under
 /opt/mist-weather/venv from bundled wheels (no network at install time).
EOF
chmod 644 "$STAGE/DEBIAN/control"

cat > "$STAGE/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
PREFIX="${MIST_PREFIX:-}"
APP="$PREFIX/opt/mist-weather/app"
VENV="$PREFIX/opt/mist-weather/venv"
WHEELS="$PREFIX/opt/mist-weather/wheels"

if [ "$1" = "configure" ]; then
  if [ ! -x "$VENV/bin/python" ]; then
    echo "Creating MIST virtual environment in $VENV..."
    if ! python3 -m venv "$VENV" >/dev/null 2>&1 || ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
      rm -rf "$VENV"
    fi
    if [ ! -x "$VENV/bin/python" ] && command -v uv >/dev/null 2>&1; then
      echo "python3 -m venv unavailable; creating the environment with uv..."
      uv venv --python "$(readlink -f "$(command -v python3)")" --seed "$VENV" >/dev/null 2>&1 || true
    fi
    if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
      rm -rf "$VENV"
      echo "postinst: could not create a Python virtual environment with pip." >&2
      echo "postinst: install the 'python3-venv' package (sudo apt install python3-venv) and run: sudo dpkg --configure -a" >&2
      exit 1
    fi
  fi
  if ! "$VENV/bin/python" -c "import PySide6, numpy, requests" >/dev/null 2>&1; then
    echo "Installing bundled Python wheels into $VENV..."
    "$VENV/bin/python" -m pip install --disable-pip-version-check --no-index \
      --find-links "$WHEELS" -r "$APP/requirements.txt"
  fi
  if [ -z "$PREFIX" ] && command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
  fi
  if [ -z "$PREFIX" ] && command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -q -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
  fi
fi
exit 0
EOF
cat > "$STAGE/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e
exit 0
EOF
cat > "$STAGE/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
PREFIX="${MIST_PREFIX:-}"
if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
  rm -rf "$PREFIX/opt/mist-weather/venv"
  rmdir "$PREFIX/opt/mist-weather" 2>/dev/null || true
  if [ -z "$PREFIX" ] && command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
  fi
fi
exit 0
EOF
chmod 755 "$STAGE/DEBIAN/postinst" "$STAGE/DEBIAN/prerm" "$STAGE/DEBIAN/postrm"

# ---- build the .deb -------------------------------------------------------------
DEB="$DIST/${PKG_DIR_NAME}_${VERSION}_${DEB_ARCH}.deb"
if command -v dpkg-deb >/dev/null 2>&1; then
  dpkg-deb --root-owner-group --build "$STAGE" "$DEB" >/dev/null
else
  echo "build_release.sh: dpkg-deb not found; cannot build the .deb" >&2
  exit 1
fi

echo "Built: $DEB ($(du -h "$DEB" | cut -f1))"
echo "Install with: sudo apt install \"$DEB\""
