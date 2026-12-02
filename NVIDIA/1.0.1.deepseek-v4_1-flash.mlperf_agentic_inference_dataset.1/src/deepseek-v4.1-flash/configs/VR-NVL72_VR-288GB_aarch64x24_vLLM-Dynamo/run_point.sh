#!/usr/bin/env bash
# Freeze one point (disaggregated XP DEP2 + 1D DEP<N>, or aggregated N x DEP4) and, with --submit, submit it.
# The job runs the recipe exactly as written (a frozen copy in the run folder); the launcher overrides no recipe value.
set -euo pipefail
usage() { echo "Usage: point_<C>/run.sh --dry-run|--submit" >&2; }
[[ $# -eq 2 ]] || { usage; exit 2; }
POINT_DIR=$(cd "$1" && pwd)
ACTION=$2
case "$ACTION" in --dry-run|--submit) ;; *) usage; exit 2 ;; esac
RECIPE_DIR=$(cd "$POINT_DIR/.." && pwd)
REPO_ROOT=$(git -C "$RECIPE_DIR" rev-parse --show-toplevel)
# The launcher requires sflow installed at b8afb5b86b3f46d9fa771531990fc7afaefc69b9.
if [[ -z ${SFLOW:-} ]]; then
  for SFLOW in "$REPO_ROOT/.venv/bin/sflow" "$REPO_ROOT/build/.venv/bin/sflow" \
      "$REPO_ROOT/build/Rubin_disagg_campaign/venv_launcher/bin/sflow"; do
    [[ -x "$SFLOW" && -x "${SFLOW%/*}/python" ]] && break
  done
fi
[[ -x "$SFLOW" && -x "${SFLOW%/*}/python" ]] || { echo "ERROR: no usable sflow venv: $SFLOW" >&2; exit 1; }
# Runs land in $RECIPE_DIR/run_logs/runs/<point>_<UTC time> (frozen recipe/, slurm_job.sh, output/).
exec "${SFLOW%/*}/python" "$RECIPE_DIR/tools/disagg_launch.py" "$POINT_DIR" --sflow "$SFLOW" "$ACTION"
