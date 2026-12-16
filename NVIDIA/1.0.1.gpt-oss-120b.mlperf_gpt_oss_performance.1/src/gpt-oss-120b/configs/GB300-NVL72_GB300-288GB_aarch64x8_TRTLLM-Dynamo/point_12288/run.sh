#!/usr/bin/env bash
# point_12288: launch this point with nv-sflow; see ../README.md "Launching a point".
set -euo pipefail
POINT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec "$POINT_DIR/../run_point.sh" "$POINT_DIR" "$@"
