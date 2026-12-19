#!/usr/bin/env bash
# Root convenience wrapper for the user-level Linux installer in packaging/.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/packaging/install-linux.sh" "$@"
