#!/usr/bin/env bash
# Create mist-weather/.venv and install runtime + development dependencies.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
cd "$HERE"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python 3.10+ is required (set PYTHON=/path/to/python3 to override)." >&2
  exit 1
fi
"$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python 3.10+ required, found {sys.version.split()[0]}")
PY
if [ ! -x ".venv/bin/python" ]; then
  "$PYTHON_BIN" -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements-dev.txt
echo
echo "Ready. Run the app with ./run.sh, or the tests with:"
echo "  QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q"
