#!/usr/bin/env bash
# Run MIST from this checkout using its local .venv.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$HERE/.venv/bin/python" ]; then
  echo "No .venv found. Run ./setup-dev.sh first (or ./install-linux.sh for a user install)." >&2
  exit 1
fi
cd "$HERE"
exec "$HERE/.venv/bin/python" -m mist_weather "$@"
