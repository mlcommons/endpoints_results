#!/usr/bin/env bash
# Baseline curve for DeepSeek-V4.1-Flash on 8x MI300X, run to the MLPerf Endpoints v1.0
# agentic rules so the points can be submitted: official client config (613-multiple
# trajectories, stop_issuing false, salting, tool delays, inline accuracy), every point on
# one unchanged TP4 x 2 server engaging all 8 GPUs, and SWE-bench (--mode both) at the
# four mandatory points, in the same client run as their performance measurement.
#
#   ./baseline.sh                   # run in tmux; waits for profile.sh to free the GPUs
#   NO_WAIT=1 POINTS="40:613:mandatory" ./baseline.sh
#
# Each point is CONC:TRAJECTORIES[:mandatory]. With C_min 32 and C_max 1024 the regions
# are ultra-low <=32, low 33-42, medium 43-131, high 132-1024 (regions.py); the mandatory
# points are 32, 40, 64 and 256. Trajectories give at least 4.8 per user (the H200
# submission's rule), which keeps every performance window above the §6.2 minimum.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
POINTS=${POINTS:-"32:613:mandatory 40:613:mandatory 64:613:mandatory 128:1226 256:1839:mandatory 512:3065 1024:5517"}
PORT=8000
NAME=dsv41-${USER}-gpu0-7
LOG=$HERE/logs/baseline_$(date -u +%Y%m%d-%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
say() { echo "$(date -u +%FT%TZ) $*"; }

"$HERE/regions.py" --cmax 1024 --points "$(tr ' ' '\n' <<<"$POINTS" | cut -d: -f1 | paste -sd,)" \
  --mandatory "$(tr ' ' '\n' <<<"$POINTS" | grep ':mandatory$' | cut -d: -f1 | paste -sd,)" \
  || { say "point plan breaks the region rules; not starting"; exit 1; }

if [ -z "${NO_WAIT:-}" ]; then
  say "waiting for profile.sh to release the GPUs (logs/profile_gpu_done)"
  until [ -f "$HERE/logs/profile_gpu_done" ]; do sleep 60; done
fi

if grep -q ':mandatory' <<<"$POINTS"; then
  "$HERE/start_swebench_service.sh" || { say "SWE-bench service not available; not starting"; exit 1; }
fi

start_server() {
  docker rm -f "$NAME-r0" "$NAME-r1" "$NAME-router" >/dev/null 2>&1
  for _ in $(seq 30); do   # GPU memory can take a minute to drain after the previous server
    busy=$(rocm-smi --showmemuse | grep -oP 'VRAM%\): \K[0-9]+' | awk '$1>1' | wc -l)
    [ "$busy" -eq 0 ] && break; sleep 20
  done
  say "starting $NAME: TP4 x 2 replicas, max-num-seqs 1024"
  GPUSET=0-7 PORT=$PORT NAME=$NAME MAX_NUM_SEQS=1024 "$HERE/serve.sh"
}

start_server || { say "server failed to start; giving up"; exit 1; }

for point in $POINTS; do
  IFS=: read -r CONC TRAJ ROLE <<<"$point"
  if ! curl -sf "http://localhost:$PORT/health" >/dev/null; then
    say "server not healthy before C$CONC; restarting"
    start_server || { say "restart failed; stopping the baseline here"; break; }
  fi
  out=$(CONTAINER=$NAME PORT=$PORT "$HERE/run_point.sh" "$CONC" official "${ROLE:-}" "$TRAJ")
  echo "$out"
  RUN=$HERE/runs/$(grep -oP 'launched \K\S+' <<<"$out")
  say "C$CONC ($TRAJ trajectories${ROLE:+, $ROLE: performance + SWE-bench}) running in $RUN"
  until grep -q '^client exit' "$RUN/server_configs/provenance.txt" 2>/dev/null; do sleep 60; done
  say "C$CONC: $(grep '^client exit' "$RUN/server_configs/provenance.txt")"
  "$HERE/check_point.py" --summary ${ROLE:+--mandatory} "$RUN" | tail -1
  echo "$RUN ${ROLE:-choice}" >> "$HERE/logs/baseline_runs.txt"
done

say "all points done; stopping the server to free the GPUs"
docker rm -f "$NAME-r0" "$NAME-r1" "$NAME-router" >/dev/null 2>&1
: > "$HERE/logs/baseline_check.txt"; : > "$HERE/logs/baseline_summary.txt"
while read -r run role; do
  flag=(); if [ "$role" = mandatory ]; then flag=(--mandatory); fi
  "$HERE/check_point.py" "${flag[@]}" "$run" >> "$HERE/logs/baseline_check.txt" 2>&1
  "$HERE/check_point.py" --summary "${flag[@]}" "$run" | tail -1 >> "$HERE/logs/baseline_summary.txt"
done < "$HERE/logs/baseline_runs.txt"
cat "$HERE/logs/baseline_summary.txt"
