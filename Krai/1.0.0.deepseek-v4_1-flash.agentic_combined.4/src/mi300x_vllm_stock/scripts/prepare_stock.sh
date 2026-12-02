#!/usr/bin/env bash
# Build and verify the stock submission tree from run directories.
#   scripts/prepare_stock.sh <version> <target_cohort> <run_dir> [<run_dir> ...]
#   e.g. scripts/prepare_stock.sh s1.0 2026-11-C1 $(awk '{print $1}' /home/kasun/dsv41/logs/baseline_runs.txt | grep -v 20261022-1[67])
#   env: ROOT (default /mnt/llm_data/krai/kasun/submission_stock_<version>)   NOTE="one line for RELEASE"   FORCE=1 (rebuild)
# Never pushes and never touches PRISM.
set -euo pipefail
VER="${1:?version, e.g. s1.0}"; COHORT="${2:?target cohort, e.g. 2026-11-C1}"; shift 2
[ $# -ge 1 ] || { echo "usage: $0 <version> <cohort> <run_dir>..." >&2; exit 2; }
HERE="$(cd "$(dirname "$0")/.." && pwd)"; DSV="$(cd "$HERE/../.." && pwd)"
ROOT="${ROOT:-/mnt/llm_data/krai/kasun/submission_stock_${VER}}"
if [ -e "$ROOT" ]; then
  [ "${FORCE:-0}" = 1 ] || { echo "$ROOT exists (FORCE=1 to rebuild)" >&2; exit 1; }
  rm -rf "${ROOT:?}/runs" "${ROOT:?}/shared"
fi
IMAGE=$(grep -oE '^IMAGE=\$\{IMAGE:-[^}]+' "$DSV/serve.sh" | sed 's/^IMAGE=${IMAGE:-//')
declare -A SEEN; CS=()
for RUN in "$@"; do
  BC="$RUN/server_configs/bench_config_resolved.yaml"
  [ -f "$BC" ] && [ -f "$RUN/report.txt" ] && [ -f "$RUN/server_configs/provenance.txt" ] || { echo "not a finished run: $RUN" >&2; exit 1; }
  C=$(grep -m1 -oE "target_concurrency: *[0-9]+" "$BC" | grep -oE "[0-9]+$")
  T=$(grep -m1 -oE "num_trajectories_to_issue: *[0-9]+" "$BC" | grep -oE "[0-9]+$")
  [ $(( T % 613 )) = 0 ] || { echo "C$C: $T trajectories is a debug run ($RUN)" >&2; exit 1; }
  [ -z "${SEEN[$C]:-}" ] || { echo "C$C given twice: ${SEEN[$C]} and $RUN" >&2; exit 1; }
  IMG=$(awk '/^image:/{print $2}' "$RUN/server_configs/provenance.txt")
  [ "$IMG" = "$IMAGE" ] || { echo "C$C ran $IMG, not the stock image $IMAGE" >&2; exit 1; }
  grep -q "^Total samples failed: 0$" "$RUN/report.txt" || { echo "C$C has failed samples ($RUN)" >&2; exit 1; }
  SEEN[$C]="$RUN"; CS+=("$C")
done
mkdir -p "$ROOT/runs"
for C in $(printf '%s\n' "${CS[@]}" | sort -n); do bash "$HERE/scripts/finalize_point_stock.sh" "${SEEN[$C]}" "$ROOT" "$COHORT"; done
bash "$HERE/scripts/make_shared_stock.sh" "$ROOT"
{ echo "$VER  $(date -u +%F)  stock image, points: $(printf 'C%s ' $(printf '%s\n' "${CS[@]}" | sort -n))cohort $COHORT  image $IMAGE"
  [ -n "${NOTE:-}" ] && echo "$NOTE"
  for C in $(printf '%s\n' "${CS[@]}" | sort -n); do echo "  C$C <- run $(basename "${SEEN[$C]}")"; done; } > "$ROOT/RELEASE"
if python3 "$HERE/scripts/verify_stock.py" "$ROOT/runs" > "$ROOT/verify_report.txt" 2>&1; then
  echo "$VER: READY ($(grep -c '^PASS' "$ROOT/verify_report.txt") checks) -> $ROOT"
else
  grep '^FAIL' "$ROOT/verify_report.txt" >&2; echo "$VER: NOT READY ($(grep -c '^FAIL' "$ROOT/verify_report.txt") failures), see $ROOT/verify_report.txt" >&2; exit 1
fi
