#!/usr/bin/env bash
# The two remaining points of the stock submission: C384 and C512, submitter's choice,
# on the exact 21-22 Oct baseline image, flags and client, except a per-point server layout:
#   tp4x2  two TP4 replicas behind nginx, max-num-seqs 192 per replica (the baseline layout + cap)
#   tp2x4  four TP2 replicas behind HAProxy, max-num-seqs 192, gpu-memory-utilization 0.95
#          (Hasith's r1.2 C512 layout; the extra memory is needed for the KV cache at TP2)
# C384 always runs tp4x2. C512's layout is read from logs/stock_tail.c512_layout when the
# chain reaches it (default tp2x4), so it can be changed while C384 runs.
#
#   ./stock_tail.sh --preflight          # checks only, no GPU
#   tmux new -d -s dsv41-stock ./stock_tail.sh   # waits for all 8 GPUs, then runs both points
#   POINTS="512:3065:file" ./stock_tail.sh       # a subset (conc:trajectories:layout|file)
#
# Waits until every GPU has been free for WAIT_FREE_MIN minutes and no vllm-fast-* container
# exists; touch logs/stock_tail.hold to pause before the server starts. Results are appended
# to logs/baseline_runs.txt; check_point output goes to logs/stock_tail_check.txt.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$HERE/logs/stock_tail.log
BASE=$HERE/runs/C128-20261022-064407           # a baseline point: the reference for every check
NAME=dsv41-${USER}-gpu0-7; PORT=8000
C512_LAYOUT_FILE=$HERE/logs/stock_tail.c512_layout
WAIT_FREE_MIN=${WAIT_FREE_MIN:-5}
ALL_CONTAINERS=("$NAME-r0" "$NAME-r1" "$NAME-r2" "$NAME-r3" "$NAME-router")
export GPUSET=0-7 PORT NAME MAX_NUM_SEQS=192 TRITON_CACHE=off
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }

layout_env() {  # layout_env <tp4x2|tp2x4>: the serve.sh settings for a layout, as env assignments
  case "$1" in
    tp4x2) echo "LAYOUT=dp2 ROUTER=nginx GPU_MEM=0.9" ;;
    tp2x4) echo "LAYOUT=tp2x4 ROUTER=haproxy GPU_MEM=0.95" ;;
    *) echo "unknown layout $1" >&2; return 1 ;;
  esac
}

dry_args() {  # dry_args <layout>: the vLLM arguments one replica of the layout would get
  local gpuset=0-3 mem=0.9; [ "$1" = tp2x4 ] && { gpuset=0-1; mem=0.95; }
  GPUSET=$gpuset PORT=8101 NAME=x GPU_MEM=$mem DRY_RUN=1 "$HERE/serve.sh" 2>&1 | grep -E '^docker run' | tail -1 \
    | sed -E 's/.*@sha256:[0-9a-f]+ //' | sed -E "s/\\\\'//g; s/\\\\//g"
}

preflight() {
  local ok=0
  local base_args; base_args=$(grep -oE 'server args: .*' "$BASE/server_configs/provenance.txt" | sed 's/^server args: serve //')
  local d
  d=$(diff <(tr ' ' '\n' <<<"$base_args" | grep -v '^$') <(tr ' ' '\n' <<<"$(dry_args tp4x2)" | grep -v '^$') | grep '^[<>]' | tr '\n' ' ')
  if [ "$d" = "< 1024 > 192 " ]; then say "preflight tp4x2: vLLM args identical to the baseline except max-num-seqs 1024 -> 192"
  else say "preflight FAIL tp4x2: vLLM args differ from the baseline: $d"; ok=1; fi
  d=$(diff <(tr ' ' '\n' <<<"$base_args" | grep -v '^$') <(tr ' ' '\n' <<<"$(dry_args tp2x4)" | grep -v '^$') | grep '^[<>]' | tr '\n' ' ')
  if [ "$d" = "< 4 > 2 < 0.9 > 0.95 < 1024 > 192 " ]; then say "preflight tp2x4: vLLM args identical to the baseline except TP 4 -> 2, gpu-memory 0.9 -> 0.95, max-num-seqs 1024 -> 192"
  else say "preflight FAIL tp2x4: unexpected arg differences: $d"; ok=1; fi
  local base_img; base_img=$(grep -oE '^image: \S+' "$BASE/server_configs/provenance.txt" | cut -d' ' -f2)
  local now_img; now_img=$(grep -oE '^IMAGE=\$\{IMAGE:-[^}]+' "$HERE/serve.sh" | sed 's/^IMAGE=${IMAGE:-//')
  if [ "$base_img" = "$now_img" ]; then say "preflight: image $now_img"; else say "preflight FAIL: image differs ($now_img)"; ok=1; fi
  docker image inspect "$now_img" >/dev/null 2>&1 && say "preflight: image present locally" || { say "preflight FAIL: image not present"; ok=1; }
  local env_now; env_now=$(GPUSET=0-3 PORT=8101 NAME=x DRY_RUN=1 "$HERE/serve.sh" 2>&1 | grep -E '^docker run' | tail -1 | tr ' ' '\n' | grep -E '^-e$' -A1 | grep -vE '^(-e|--)$' | tr '\n' ' ')
  local env_base="VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 AITER_TRITON_LOG_LEVEL=ERROR VLLM_USE_BREAKABLE_CUDAGRAPH=0 OMP_NUM_THREADS=1 VLLM_USE_RUST_FRONTEND=1 PYTHONUNBUFFERED=1 "
  if [ "$env_now" = "$env_base" ]; then say "preflight: container environment identical"; else say "preflight FAIL: environment differs: $env_now"; ok=1; fi
  local mounts; mounts=$(GPUSET=0-3 PORT=8101 NAME=x DRY_RUN=1 "$HERE/serve.sh" 2>&1 | grep -E '^docker run' | tail -1 | tr ' ' '\n' | grep -E '^-v$' -A1 | grep -vE '^(-v|--)$' | tr '\n' ' ')
  if [ "$mounts" = "/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash:/models/DeepSeek-V4.1-Flash:ro " ]; then say "preflight: only the model mount"; else say "preflight FAIL: mounts differ: $mounts"; ok=1; fi
  local base_client; base_client=$(grep -oE 'client: inference_endpoint \S+' "$BASE/server_configs/provenance.txt" | cut -d' ' -f3)
  local now_client; now_client=$(git -C /home/kasun/endpoints rev-parse HEAD)
  if [ "$base_client" = "$now_client" ] && [ -z "$(git -C /home/kasun/endpoints status --short)" ]; then say "preflight: client at $now_client, clean"; else say "preflight FAIL: client commit/tree differs"; ok=1; fi
  # Render the template exactly as run_point.sh does, with the baseline point's values: must equal its resolved config.
  local tdiff; tdiff=$(sed -e "s|__CONC__|128|" -e "s|__STOP_EARLY__|false|" -e "s|__TRAJ__|1226|" -e "s|__PORT__|8000|" \
                           -e "s|__REPORT_DIR__|$BASE|" -e "s|__SWEBENCH_TOKEN__|unset|" "$HERE/bench_template.yaml" \
                       | diff - "$BASE/server_configs/bench_config_resolved.yaml" | grep -c '^[<>]')
  if [ "$tdiff" -eq 0 ]; then say "preflight: client config renders byte-identical to the baseline's (ruleset $(grep -oE 'ruleset: \S+' "$HERE/bench_template.yaml" | cut -d' ' -f2), salt on)"; else say "preflight FAIL: client template differs from the baseline config ($tdiff lines)"; ok=1; fi
  sha256sum -c <(echo "$(grep -oE 'dataset sha256: \S+' "$BASE/server_configs/provenance.txt" | cut -d' ' -f3)  /home/kasun/mlperf-datasets/agentic/mlperf_agentic_inference_dataset.jsonl") >/dev/null 2>&1 && say "preflight: dataset SHA-256 matches" || { say "preflight FAIL: dataset SHA-256"; ok=1; }
  (cd "$HERE/tokenizers/deepseek-v4.1-flash" && sha256sum -c SHA256SUMS >/dev/null 2>&1) && say "preflight: tokenizer SHA256SUMS match" || { say "preflight FAIL: tokenizer"; ok=1; }
  diff <(sed -e "s|@ROUTER_PORT@|8000|" -e "s|@R0_PORT@|8101|" -e "s|@R1_PORT@|8102|" "$HERE/nginx_dp2_router.conf") "$HERE/logs/nginx_dp2_router_dsv41-kasun-gpu0-7.conf" >/dev/null && say "preflight: nginx router config identical to the baseline's" || { say "preflight FAIL: nginx router config"; ok=1; }
  local hp=/mnt/llm_data/krai/mlperf/runs/fast_full-c512-tp2x4-haproxy_C512/server_configs/haproxy_router.cfg
  if diff <(grep -E '^\s+(balance|stick|option|timeout|mode)' "$HERE/haproxy_router.cfg" | sort) <(grep -E '^\s+(balance|stick|option|timeout|mode)' "$hp" | sort) >/dev/null; then say "preflight: HAProxy policy identical to Hasith's r1.2 C512 router"; else say "preflight FAIL: HAProxy policy differs from Hasith's"; ok=1; fi
  for img in nginx:1.27.5-alpine haproxy:3.0.12-alpine; do docker image inspect $img >/dev/null 2>&1 || { say "preflight FAIL: $img not present"; ok=1; }; done
  "$HERE/regions.py" --cmax 512 --points 32,40,64,128,256,384,512 --mandatory 32,40,64,256 2>&1 | grep -q '^plan OK' && say "preflight: 7-point plan valid with C_max 512 (384 and 512 submitter's choice)" || { say "preflight FAIL: regions plan"; ok=1; }
  [ "$(df --output=avail -BG /home/kasun | tail -1 | tr -dc 0-9)" -ge 50 ] && say "preflight: disk ok" || { say "preflight FAIL: disk"; ok=1; }
  say "preflight: C512 layout file says $(cat "$C512_LAYOUT_FILE" 2>/dev/null || echo 'tp2x4 (default)')"
  return $ok
}

gpus_free() {  # all 8 GPUs at <=1 % VRAM and no vllm-fast-* container
  [ "$(rocm-smi --showmemuse 2>/dev/null | grep -oP 'VRAM%\): \K[0-9]+' | awk '$1>1' | wc -l)" -eq 0 ] \
    && [ -z "$(docker ps --format '{{.Names}}' | grep -E '^vllm-fast')" ]
}

stop_server() {
  docker rm -f "${ALL_CONTAINERS[@]}" >/dev/null 2>&1
  for _ in $(seq 30); do gpus_free && return 0; sleep 10; done
  say "GPUs did not drain after stopping the server"; return 1
}

CURRENT_LAYOUT=""
start_server() {  # start_server <layout>
  local layout=$1 t0=$SECONDS
  stop_server
  say "starting $NAME as $layout ($(layout_env "$layout"), max-num-seqs 192, baseline image and flags)"
  if env $(layout_env "$layout") "$HERE/serve.sh" >> "$LOG" 2>&1; then
    CURRENT_LAYOUT=$layout; say "server up in $((SECONDS - t0)) s"; return 0
  fi
  say "server failed to start"; CURRENT_LAYOUT=""; return 1
}

stop_client() {  # stop_client <run_dir>: the client and its spawned workers, by process group
  local main pgid
  main=$(pgrep -u "$USER" -f "inference-endpoin[t] benchmark from-config --config $1/" | head -1)
  [ -n "$main" ] || return 0
  pgid=$(ps -o pgid= -p "$main" | tr -d ' ')
  [ -n "$pgid" ] && kill -- -"$pgid" 2>/dev/null
  sleep 5
  [ -n "$pgid" ] && kill -9 -- -"$pgid" 2>/dev/null
  return 0
}

run_point() {  # run_point <conc> <trajectories> <layout>: official, choice (no SWE-bench); one retry on a client init failure
  local conc=$1 traj=$2 layout=$3 out run
  for attempt in 1 2; do
    out=$(CONTAINER=$NAME PORT=$PORT "$HERE/run_point.sh" "$conc" official "" "$traj" 2>&1) || { say "C$conc: launch failed: $out"; return 1; }
    run=$HERE/runs/$(grep -oP 'launched \K\S+' <<<"$out")
    echo "stock-submission tail point: layout $layout ($(layout_env "$layout")), max-num-seqs 192 per replica; baseline image, flags and client otherwise" >> "$run/server_configs/provenance.txt"
    say "C$conc ($traj trajectories, choice, $layout) running in $run"
    until grep -q '^client exit' "$run/server_configs/provenance.txt" 2>/dev/null; do
      if ! curl -sf -m 10 "http://localhost:$PORT/health" >/dev/null; then say "C$conc: server stopped answering"; break; fi
      sleep 60
    done
    say "C$conc: $(grep '^client exit' "$run/server_configs/provenance.txt" || echo 'client did not exit (server down)')"
    if grep -q 'client exit 0' "$run/server_configs/provenance.txt" && [ -f "$run/performance/result_summary.json" ]; then
      echo "$run choice" >> "$HERE/logs/baseline_runs.txt"
      "$HERE/check_point.py" "$run" 2>&1 | tee -a "$HERE/logs/stock_tail_check.txt" | tail -3 | tee -a "$LOG"
      return 0
    fi
    if grep -q 'Workers failed to initialize' "$run/client.log" 2>/dev/null; then
      say "C$conc: client workers failed to initialise; retrying once"; mv "$run" "$run.failed-init"; continue
    fi
    say "C$conc: run did not complete; not recorded"; stop_client "$run"; mv "$run" "$run.failed"; return 1
  done
  return 1
}

if ! preflight; then say "preflight failed; nothing started"; exit 1; fi
[ "${1:-}" = --preflight ] && { say "preflight OK"; exit 0; }

say "waiting for all 8 GPUs free for $WAIT_FREE_MIN min (hold file: logs/stock_tail.hold)"
free_since=0
while :; do
  if gpus_free && [ ! -e "$HERE/logs/stock_tail.hold" ]; then
    [ "$free_since" -eq 0 ] && free_since=$(date +%s)
    [ $(( $(date +%s) - free_since )) -ge $((WAIT_FREE_MIN * 60)) ] && break
  else free_since=0; fi
  sleep 30
done
say "GPUs free"
for p in ${POINTS:-384:2452:tp4x2 512:3065:file}; do
  IFS=: read -r conc traj layout <<<"$p"
  [ "$layout" = file ] && layout=$(cat "$C512_LAYOUT_FILE" 2>/dev/null || echo tp2x4)
  layout_env "$layout" >/dev/null || { say "C$conc: bad layout '$layout'; skipping"; continue; }
  if [ "$CURRENT_LAYOUT" != "$layout" ] || ! curl -sf "http://localhost:$PORT/health" >/dev/null; then
    start_server "$layout" || { say "cannot start $layout; stopping the chain"; break; }
  fi
  run_point "$conc" "$traj" "$layout" || say "C$conc did not complete"
done
stop_server
say "done; GPUs released"
"$HERE/check_point.py" --summary $(awk '{print $1}' "$HERE/logs/baseline_runs.txt") 2>&1 | tee -a "$LOG"
