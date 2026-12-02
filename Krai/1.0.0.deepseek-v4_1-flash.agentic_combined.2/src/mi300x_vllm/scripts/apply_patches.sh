#!/usr/bin/env bash
# Resolve the effective kernel-patch overlay set: KEPT patches from patches/MANIFEST
# (in order) plus any candidate ids passed as arguments.
#
# Usage:
#   scripts/apply_patches.sh mounts [candidate-id ...]   # one HOST:CONTAINER:ro line per overlay file
#   scripts/apply_patches.sh ids    [candidate-id ...]   # the effective ordered patch ids
#
# Conventions: see patches/README.md. A patch id is a directory under patches/ whose
# files/ subtree mirrors absolute container paths. On a container-path conflict the
# later patch wins (a warning goes to stderr).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PDIR="$REPO/patches"
MODE="${1:-mounts}"; shift || true

ids=()
# SKIP_MANIFEST=1: resolve only the candidate ids given on the command line (e.g. a dev run on a frozen
# image that already contains the KEPT stack, plus one candidate overlay)
if [ -f "$PDIR/MANIFEST" ] && [ "${SKIP_MANIFEST:-0}" != 1 ]; then
  while IFS= read -r line; do
    line="${line%%#*}"; line="$(echo "$line" | xargs || true)"
    [ -n "$line" ] && ids+=("$line")
  done < "$PDIR/MANIFEST"
fi
for extra in "$@"; do [ -n "$extra" ] && ids+=("$extra"); done
[ "${#ids[@]}" -gt 0 ] || exit 0

if [ "$MODE" = ids ]; then printf '%s\n' "${ids[@]}"; exit 0; fi
[ "$MODE" = mounts ] || { echo "usage: $0 mounts|ids [candidate-id ...]" >&2; exit 1; }

declare -A src by   # container path -> host file / owning patch id (later patch wins)
order=()
for id in "${ids[@]}"; do
  d="$PDIR/$id"
  [ -d "$d/files" ] || { echo "ERROR: patch '$id' has no files/ dir under $d" >&2; exit 1; }
  while IFS= read -r f; do
    rel="${f#"$d/files/"}"
    ctr="/$rel"
    if [ -n "${by[$ctr]:-}" ]; then
      echo "WARNING: $ctr provided by both '${by[$ctr]}' and '$id' — '$id' wins" >&2
    else
      order+=("$ctr")
    fi
    by[$ctr]="$id"; src[$ctr]="$f"
  done < <(find "$d/files" -type f ! -name .gitkeep | sort)
done
for ctr in "${order[@]}"; do printf '%s\n' "${src[$ctr]}:$ctr:ro"; done
