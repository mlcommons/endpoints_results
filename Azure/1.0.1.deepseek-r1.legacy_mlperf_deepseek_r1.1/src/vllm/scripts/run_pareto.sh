#!/usr/bin/env bash
# Runs the points of README step 3 one after another with run_benchmark.sh: the dedicated Offline point and
# the 7 fixed-concurrency points, highest concurrency first, and stops everything after TIME_LIMIT_H hours.
#
# Usage:
#   ./scripts/run_pareto.sh                          # all 8 submitted points
#   POINTS="offline 2048 1536" ./scripts/run_pareto.sh   # only these points
#   TIME_LIMIT_H=12 ./scripts/run_pareto.sh          # another time limit (default 24)
#   FORCE=1 ./scripts/run_pareto.sh                  # also rerun points that already have a complete result
#
# Resumable: a point whose results/<tag>/ already holds a complete run (every request answered, and the
# accuracy result for the accuracy points) is skipped, so after an interruption just run it again.
# Consecutive points with the same server configuration share one vLLM server (KEEP_SERVER=1): every point
# uses DP8 through c192, then TP8 for c45 and c32. The server is removed at
# the end, at the time limit and on Ctrl+C. Each point runs in its own process group; a point still running
# at the time limit gets SIGTERM on its whole group (and SIGKILL 10 minutes later). A failed point does not
# stop the sweep. At the end a summary lists each point's outcome, throughput and accuracy.
set -uo pipefail

SETUPS=$(cd "$(dirname "$0")/.." && pwd)
TIME_LIMIT_H=${TIME_LIMIT_H:-24}
LOG_DIR=$SETUPS/logs
TS=$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG_DIR"
exec > >(tee "$LOG_DIR/run_pareto_$TS.log") 2>&1

log() { echo "[$(date +%H:%M:%S)] $*"; }

# ACCURACY CONCURRENCY SERVER N_SAMPLES (README step 3). C_min = 32 and C_max = 2048 give the regions
# Ultra Low 1-32, Low 33-45, Medium 46-192, High 193-2048; an accuracy run in each (c32, c45, c192, c2048)
# and at the dedicated Offline point. One pass (4,388 requests) per point.
ALL_POINTS=(
  "1 offline dp8 4388"
  "1 2048    dp8 4388"
  "0 1536    dp8 4388"
  "0 1024    dp8 4388"
  "0 512     dp8 4388"
  "1 192     dp8 4388"
  "1 45      tp8 4388"
  "1 32      tp8 4388"
)
SELECTED=()
for p in "${ALL_POINTS[@]}"; do
  read -r _ c _ _ <<< "$p"
  if [[ -z "${POINTS:-}" ]] || [[ " $POINTS " == *" $c "* ]]; then SELECTED+=("$p"); fi
done
if (( ${#SELECTED[@]} == 0 )); then
  echo "POINTS=\"$POINTS\" matches none of: offline 2048 1536 1024 512 192 45 32" >&2
  exit 1
fi

remove_containers() {
  docker rm -f dsr1-vllm dsr1-lcb-service > /dev/null 2>&1
  return 0
}

# complete <result dir> <accuracy 0|1>: 0 if the folder holds a finished run with every request answered.
complete() {
  python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
run, acc = Path(sys.argv[1]), sys.argv[2] == "1"
try:
    s = json.loads((run / "performance/result_summary.json").read_text())
    ok = s["n_samples_issued"] > 0 and s["n_samples_completed"] == s["n_samples_issued"] and not s.get("n_samples_failed")
    if acc:
        e = [x for x in json.loads((run / "accuracy/accuracy_results.json").read_text())["accuracy_scores"]
             if x.get("dataset_type") == "accuracy"]
        c = (e[0].get("response_counts") or {}) if e else {}
        ok = ok and bool(e) and e[0].get("complete") and not (c.get("empty") or c.get("missing"))
except (OSError, KeyError, ValueError, IndexError):
    ok = False
sys.exit(0 if ok else 1)
PY
}

# GPUs with more than 5% VRAM in use (our own kept server excluded: run_benchmark.sh reuses or replaces it).
busy_gpus() {
  docker inspect -f '{{.State.Running}}' dsr1-vllm 2>/dev/null | grep -q true && return 0
  rocm-smi --showmemuse --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /card/ && $2 + 0 > 5 { print substr($1, 5) }'
}
wait_gpus_free() {   # <max seconds>: 0 once no GPU is busy, 1 if still busy at the end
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
TAGS=()
for p in "${SELECTED[@]}"; do
  read -r acc c server n <<< "$p"
  tag=$([[ "$c" == offline ]] && echo offline || echo "conc$c")_$server
  name="$c ($server, $n requests$([[ "$acc" == 1 ]] && echo ', +accuracy'))"
  if [[ "${FORCE:-0}" != 1 ]] && complete "$SETUPS/results/$tag" "$acc"; then
    SUMMARY+=("$name: already complete in results/$tag (FORCE=1 reruns it)")
    TAGS+=("$tag")
    continue
  fi
  left=$((DEADLINE - SECONDS))
  (( left > 0 )) || { SUMMARY+=("$name: skipped (time limit)"); continue; }
  log "===== $name (time left $((left / 60)) min)"
  if ! wait_gpus_free $(( left < 900 ? left : 900 )); then
    SUMMARY+=("$name: skipped (GPUs busy)")
    continue
  fi
  start=$SECONDS
  conc=$([[ "$c" == offline ]] || echo "$c")
  ACCURACY=$acc CONCURRENCY=$conc SERVER=$server N_SAMPLES=$n KEEP_SERVER=1 setsid "$SETUPS/scripts/run_benchmark.sh" &
  child=$!   # also the process group id: setsid in a fresh background child does not fork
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
    interrupted:*) remove_containers; SUMMARY+=("$name: interrupted ($took), incomplete"); break ;;
    time_limit:*)  remove_containers; SUMMARY+=("$name: stopped at the time limit ($took), incomplete") ;;
    *:0)           SUMMARY+=("$name: done ($took)"); TAGS+=("$tag") ;;
    *)             remove_containers; SUMMARY+=("$name: failed with exit code $rc ($took); see logs/") ;;
  esac
done
remove_containers

log "===== Summary"
for s in "${SUMMARY[@]}"; do echo "  $s"; done
echo
echo "Results (results/<tag>/performance/result_summary.json, accuracy/accuracy_results.json):"
for tag in "${TAGS[@]}"; do
  python3 - "$SETUPS/results/$tag" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
s = json.loads((run / "performance/result_summary.json").read_text())
acc = run / "accuracy/accuracy_results.json"
score = next((f"{e['score']:.2f}" for e in json.loads(acc.read_text())["accuracy_scores"]
              if e.get("dataset_type") == "accuracy"), "-") if acc.exists() else "-"
print(f"  {run.name:16} {s['tps']:8,.0f} tok/s  {s['n_samples_completed']}/{s['n_samples_issued']} requests  "
      f"{s['duration_ns'] / 3.6e12:5.2f} h  accuracy {score} (gate 80.5446)")
PY
done
