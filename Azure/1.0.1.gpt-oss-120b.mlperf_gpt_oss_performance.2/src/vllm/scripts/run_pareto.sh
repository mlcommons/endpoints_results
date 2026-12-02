#!/usr/bin/env bash
# Runs the fixed-concurrency points of README step 3 one after another with
# run_benchmark.sh, and stops everything after TIME_LIMIT_H hours (default 8).
#
# Usage:
#   HF_TOKEN=hf_... ./scripts/run_pareto.sh
#   TIME_LIMIT_H=12 ./scripts/run_pareto.sh       # another time limit
#   POINTS="256 1024 2048" ./scripts/run_pareto.sh  # only these concurrencies
#
# Each point runs in its own process group. A point still running at the time
# limit gets SIGTERM on that whole group (run_benchmark.sh, the client and
# tee), so run_benchmark.sh's exit trap saves the server logs and removes its
# containers; if it has not exited 10 minutes later the group is killed and
# its containers are removed here. (SIGINT would not do: commands started in
# the background of a script ignore it.) Points not started by then are
# skipped. Ctrl+C stops the current point the same way and ends the sweep.
# Before each point it waits (up to 15 min) until the GPUs' VRAM is released:
# right after `docker rm` it still shows as used, and run_benchmark.sh refuses
# to start on busy GPUs. A failed point does not stop the sweep. At the end a
# summary lists each point's outcome and its steady-state window.
set -uo pipefail

SETUPS=$(cd "$(dirname "$0")/.." && pwd)
TIME_LIMIT_H=${TIME_LIMIT_H:-8}
LOG_DIR=$SETUPS/logs
TS=$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG_DIR"
exec > >(tee "$LOG_DIR/run_pareto_$TS.log") 2>&1

log() { echo "[$(date +%H:%M:%S)] $*"; }

# ACCURACY CONCURRENCY TP N_SAMPLES (README step 3: >= 5 dataset passes so the
# steady-state window spans >= 4 passes and the §6.2 minimum duration)
ALL_POINTS=(
  "1 32   8 31980"
  "1 48   1 31980"
  "1 128  1 31980"
  "0 256  1 31980"
  "0 1024 1 31980"
  "0 2048 1 38376"
  "1 4096 1 44772"
)
SELECTED=()
for p in "${ALL_POINTS[@]}"; do
  read -r _ c _ _ <<< "$p"
  if [[ -z "${POINTS:-}" ]] || [[ " $POINTS " == *" $c "* ]]; then SELECTED+=("$p"); fi
done
if (( ${#SELECTED[@]} == 0 )); then
  echo "POINTS=\"$POINTS\" matches none of 32 48 128 256 1024 2048 4096" >&2
  exit 1
fi
for p in "${SELECTED[@]}"; do
  read -r acc _ _ _ <<< "$p"
  if [[ "$acc" == 1 && -z "${HF_TOKEN:-}" ]]; then
    echo "The accuracy points need HF_TOKEN (see README Setup)." >&2
    exit 1
  fi
done

# The containers run_benchmark.sh may start (it removes them itself on exit).
remove_containers() {
  local names
  names=$(docker ps -a --format '{{.Names}}' | grep -E '^(gpt-oss-vllm-gpu[0-9]+|gpt-oss-lcb-service|gpt-oss-pd-proxy)$' || true)
  [[ -n "$names" ]] && docker rm -f $names > /dev/null 2>&1
  return 0
}

# GPUs (GPU_IDS, default all) with more than 5% VRAM in use, as run_benchmark.sh checks.
busy_gpus() {
  rocm-smi --showmemuse --csv 2>/dev/null |
    awk -F, -v ids=",${GPU_IDS:-}," 'NR > 1 && $1 ~ /card/ {
      g = substr($1, 5) + 0
      if ((ids == ",," || index(ids, "," g ",")) && $2 + 0 > 5) print g
    }'
}

# wait_gpus_free <max seconds>: 0 once no GPU is busy, 1 if still busy at the end.
wait_gpus_free() {
  local until=$((SECONDS + $1)) busy
  while busy=$(busy_gpus) && [[ -n "$busy" ]]; do
    (( SECONDS >= until )) && { log "GPU(s) $(echo $busy) still have >5% VRAM in use"; return 1; }
    sleep 10
  done
  return 0
}

LIMIT_S=$(awk -v h="$TIME_LIMIT_H" 'BEGIN { printf "%d", h * 3600 }')
DEADLINE=$((SECONDS + LIMIT_S))
log "Running ${#SELECTED[@]} points, time limit ${TIME_LIMIT_H} h (until $(date -d "+$LIMIT_S seconds" '+%m-%d %H:%M'))"
SUMMARY=()
DONE=()  # "<C> <TP>" of the points that finished in this sweep
for p in "${SELECTED[@]}"; do
  read -r acc c tp n <<< "$p"
  name="C=$c TP=$tp N_SAMPLES=$n"
  [[ "$acc" == 1 ]] && name+=" +accuracy"
  left=$((DEADLINE - SECONDS))
  if (( left <= 0 )); then
    SUMMARY+=("$name: skipped (time limit)")
    continue
  fi
  log "===== $name (time left $((left / 60)) min)"
  if ! wait_gpus_free $(( left < 900 ? left : 900 )); then
    SUMMARY+=("$name: skipped (GPUs busy)")
    continue
  fi
  left=$((DEADLINE - SECONDS))
  (( left > 0 )) || { SUMMARY+=("$name: skipped (time limit)"); continue; }
  start=$SECONDS
  ACCURACY=$acc CONCURRENCY=$c TP=$tp N_SAMPLES=$n setsid "$SETUPS/scripts/run_benchmark.sh" &
  child=$!  # also the process group id: setsid in a fresh background child does not fork
  stopped=""
  trap 'stopped=interrupted' INT TERM
  while kill -0 "$child" 2> /dev/null && [[ -z "$stopped" ]]; do
    (( SECONDS >= DEADLINE )) && stopped=time_limit && break
    sleep 5
  done
  if [[ -n "$stopped" ]] && kill -0 "$child" 2> /dev/null; then
    log "Stopping $name ($stopped)"
    kill -TERM -- -"$child" 2> /dev/null
    for _ in $(seq 120); do kill -0 "$child" 2> /dev/null || break; sleep 5; done
    kill -KILL -- -"$child" 2> /dev/null
  fi
  wait "$child"
  rc=$?
  trap - INT TERM
  took="$(((SECONDS - start) / 60)) min"
  case $stopped:$rc in
    interrupted:*)
      remove_containers
      SUMMARY+=("$name: interrupted ($took), incomplete")
      break
      ;;
    time_limit:*)
      remove_containers
      SUMMARY+=("$name: stopped at the time limit ($took), incomplete")
      ;;
    *:0)
      SUMMARY+=("$name: done ($took)")
      DONE+=("$c $tp")
      ;;
    *)
      remove_containers
      SUMMARY+=("$name: failed with exit code $rc ($took)")
      ;;
  esac
done

log "===== Summary"
for s in "${SUMMARY[@]}"; do echo "  $s"; done

# Steady-state window of each point finished in this sweep against Endpoints v1.0 §4.4 / §6.2:
# >= 4 super-passes in one plateau, issue-time span >= 600 s (C <= 32) or 1200 s.
echo
echo "Steady-state windows (results/conc<C>_<servers>x_tp<TP>/performance/result_summary.json):"
for p in "${DONE[@]}"; do
  read -r c tp <<< "$p"
  f=$SETUPS/results/conc${c}_$((8 / tp))x_tp$tp/performance/result_summary.json
  [[ -f "$f" ]] || continue
  python3 - "$f" "$c" <<'PY'
import json, sys
f, c = sys.argv[1], int(sys.argv[2])
ss = json.load(open(f)).get("steady_state") or {}
floor = 600 if c <= 32 else 1200
if not ss.get("found"):
    print(f"  C={c}: NO steady state ({ss.get('reason')})")
    sys.exit()
w, sw = ss["window"], ss.get("short_window") or {}
span = sw.get("window_duration_s", (w["end_ns"] - w["start_ns"]) / 1e9)
ok = w["n_super_passes"] >= 4 and span >= floor and not (ss.get("anomaly") or {}).get("detected")
print(f"  C={c}: {'OK  ' if ok else 'FAIL'} {w['n_super_passes']} super-passes, span {span:.0f} s (min {floor}), "
      f"system {ss['tps']['system']:.0f} tok/s")
PY
done
