#!/usr/bin/env bash
# FULL-DATASET runs (submission-style client config) for the 7-point frontier, after the fast frontier finishes.
# Layout per point mirrors the H200 reference: TP8 (DP1, routed for a consistent topology) for C32/C40/C64;
# 2 x TP4 replicas + nginx session router for C128..C512. SWE-bench (--mode both) at the 4 mandatory points only.
# Trajectories: 613 up to C128, 1226 at C256/C384, 2452 at C512 (H200 pattern). Needs SWEBENCH_SERVICE_AUTH_TOKEN.
set -uo pipefail
REPO=/home/hasith/MLperf_Endpoints; KB=/home/hasith/MLperf_Endpoints_Data
S=/mnt/llm_data/krai/mlperf/sweeps/20261021; RUNS=/mnt/llm_data/krai/mlperf/runs
MD=$KB/observations/kernel_sweep.md; STATE=$S/fastbench_state_full.json
FROZEN=$(awk '/^tag:/{print $2}' "$REPO/docker/frozen.lock")
TEMPLATE=$REPO/templates/bench_config.yaml.template
log() { echo "[$(date -u +%FT%TZ)] [full] $*" | tee -a "$S/overnight.log"; }
cleanup() { for c in $(docker ps -a --format '{{.Names}}' | grep -E '^vllm-fast(-[0-9]+|-router)?$'); do docker rm -f "$c" >/dev/null 2>&1; done; }
until grep -q "\[tp2x4\] 4x TP2 legs done" "$S/overnight.log" 2>/dev/null; do sleep 60; done
# high-C layout: whichever fast C512 leg had the higher client TPS (4 x TP2 = H200 recipe, or 2 x TP4); default tp4x2
# tps_of <layout-tag-prefix>: client TPS of the fast C512 leg (incl. the -e2 / -mem95 variants), else the C256 leg
tps_of() { local d; for d in "$RUNS/fast_$1-c512-e2_C512" "$RUNS/fast_$1-c512-mem95_C512" "$RUNS/fast_$1-c512_C512" "$RUNS/fast_$1-c256_C256"; do
  local t; t=$(grep -ho "TPS=[0-9.]*" "$d/summary.txt" 2>/dev/null | head -1 | cut -d= -f2); [ -n "$t" ] && { echo "$t"; return; }; done; }
T4=$(tps_of sweep-tp4x2); T2=$(tps_of sweep-tp2x4); HIGH=tp4x2
# hang workaround for C >= 512 on 2x TP4 (engines stall at >= ~200 running seqs): the args of the fast leg that passed
E2_FILE=/mnt/llm_data/krai/mlperf/sweeps/20261022/e2_args.txt; E2=()
if [ -s "$E2_FILE" ] && grep -q "TPS=[0-9]" "$RUNS/fast_sweep-tp4x2-c512-e2_C512/summary.txt" 2>/dev/null; then read -r -a E2 < "$E2_FILE"; fi
if [ -n "$T2" ] && { [ -z "$T4" ] || awk -v a="$T2" -v b="$T4" 'BEGIN{exit !(a>b)}'; }; then HIGH=tp2x4; fi
log "high-C layout decision: fast high-C client TPS 2xTP4=${T4:-n/a} 4xTP2=${T2:-n/a} -> $HIGH; C>=512 extra args: ${E2[*]:-none}"
# async scheduling: keep for all points if the fast C32 A/B gained >= 2 % per stream (sweep-tp8-c32-async vs sweep-tp8-c32)
ps_of() { grep -ho "per_stream_tok_s=[0-9.]*" "$RUNS/fast_$1_C32/summary.txt" 2>/dev/null | head -1 | cut -d= -f2; }
PA=$(ps_of sweep-tp8-c32-async); PB=$(ps_of sweep-tp8-c32); ASYNC_ARGS=()
if [ -n "$PA" ] && [ -n "$PB" ] && awk -v a="$PA" -v b="$PB" 'BEGIN{exit !(a >= 1.02*b)}'; then ASYNC_ARGS=(--server-arg --async-scheduling); fi
# the final-stack A/B on 2x TP4 (scripts/queue9_async_20261023.sh) overrides the TP8 test when present
ADEC=/mnt/llm_data/krai/mlperf/sweeps/20261022/async_decision.txt
if [ -s "$ADEC" ]; then if [ "$(cat "$ADEC")" = on ]; then ASYNC_ARGS=(--server-arg --async-scheduling); else ASYNC_ARGS=(); fi; fi
log "async-scheduling decision: TP8 test async=${PA:-n/a} vs base=${PB:-n/a}; final-stack A/B file: $(cat "$ADEC" 2>/dev/null || echo none) -> ${ASYNC_ARGS[*]:-off}"
# SWE-bench token: env, else Kasun's shared token file (group-readable); service must answer /health on :18080
if [ -z "${SWEBENCH_SERVICE_AUTH_TOKEN:-}" ] && [ -s /home/kasun/dsv41/.swebench_token ]; then
  export SWEBENCH_SERVICE_AUTH_TOKEN=$(cat /home/kasun/dsv41/.swebench_token); log "SWE-bench token taken from /home/kasun/dsv41/.swebench_token"
fi
[ -n "${SWEBENCH_SERVICE_AUTH_TOKEN:-}" ] || log "WARNING: SWEBENCH_SERVICE_AUTH_TOKEN is empty — the --mode both points will be refused by fast_bench"
if ! curl -sf -m 5 http://127.0.0.1:18080/health >/dev/null; then
  log "SWE-bench service not answering on :18080 — starting it with /home/kasun/dsv41/start_swebench_service.sh"
  bash /home/kasun/dsv41/start_swebench_service.sh >> "$S/swebench_service_start.log" 2>&1 || log "start_swebench_service.sh returned non-zero"
  sleep 20; curl -sf -m 5 http://127.0.0.1:18080/health >/dev/null && log "SWE-bench service up" || log "WARNING: SWE-bench service still down"
fi
printf '\n## 13. FULL-dataset runs, frozen image `%s` (started %s)\n\n' "$FROZEN" "$(date -u +%FT%TZ)" >> "$MD"
first=1
run_point() { local C="$1" mode="$2" traj="$3" layout="$4"; local TAG="full-c${C}"; local TO=28800
  cleanup; log "$TAG start: mode=$mode trajectories=$traj layout=$layout"
  if [ "$layout" = tp8 ]; then
    GPUS=0,1,2,3,4,5,6,7 IMAGE="$FROZEN" CLIENT_TIMEOUT=$TO bash "$REPO/scripts/fast_bench.sh" "$TAG" -c "$C" --no-patches --dp-router "${ASYNC_ARGS[@]}" \
      --template "$TEMPLATE" --mode "$mode" --trajectories "$traj" --note "FULL C$C $mode, TP8 no-EP (routed)${ASYNC_ARGS:+ async}, $traj trajectories" >> "$S/overnight.log" 2>&1 || log "fast_bench $TAG returned non-zero"
  else
    NREP=2; [ "$HIGH" = tp2x4 ] && [ "$C" -ge 128 ] && NREP=4
    HC_ARGS=(); [ "$C" -ge 512 ] && [ "$NREP" = 2 ] && HC_ARGS=("${E2[@]}")
    # 4x TP2 needs the KV headroom the fast leg used (OOM at 0.9); 256 seqs per replica is 128 above the C512 share
    [ "$NREP" = 4 ] && HC_ARGS+=(--server-arg --gpu-memory-utilization --server-arg 0.95 --server-arg --max-num-seqs --server-arg 256)
    GPUS=0,1,2,3,4,5,6,7 IMAGE="$FROZEN" CLIENT_TIMEOUT=$TO bash "$REPO/scripts/fast_bench.sh" "$TAG" -c "$C" --no-patches --replicas $NREP "${ASYNC_ARGS[@]}" "${HC_ARGS[@]}" \
      --template "$TEMPLATE" --mode "$mode" --trajectories "$traj" --note "FULL C$C $mode, ${NREP}x TP$((8/NREP)) replicas + router${ASYNC_ARGS:+ async}, $traj trajectories" >> "$S/overnight.log" 2>&1 || log "fast_bench $TAG returned non-zero"
  fi
  ISB=""; [ "$first" = 1 ] && ISB="--is-baseline"; first=0
  python3 "$REPO/microbench/report_fastbench.py" "$RUNS/fast_${TAG}_C${C}" "$TAG" "$MD" "$STATE" $ISB --note "FULL C$C $mode $layout" >> "$S/overnight.log" 2>&1 || true
  grep -h "client:\|steady" "$RUNS/fast_${TAG}_C${C}/summary.txt" 2>/dev/null | sed "s/^/[full] $TAG: /" | tee -a "$S/overnight.log"
  for f in accuracy/accuracy_results.json swe_bench_results.json performance/result_summary.json; do [ -f "$RUNS/fast_${TAG}_C${C}/$f" ] && log "$TAG: $f present"; done
  log "$TAG done"
}
# low points: TP8 single engine vs 2x TP4 replicas, decided per point by the fast legs' client TPS (2x TP4 beat TP8 at C32
# on 2026-10-23: 1916 vs 1598). "high" with NREP=2 is the replica layout; HC_ARGS apply only at C >= 512.
low_layout() { local t8 t4; t8=$(grep -ho "TPS=[0-9.]*" "$RUNS/fast_sweep-tp8-c$1_C$1/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)
  t4=$(grep -ho "TPS=[0-9.]*" "$RUNS/fast_tp4x2-c$1-base_C$1/summary.txt" 2>/dev/null | head -1 | cut -d= -f2)
  if [ -n "$t4" ] && { [ -z "$t8" ] || awk -v a="$t4" -v b="$t8" 'BEGIN{exit !(a > b)}'; }; then echo high; else echo tp8; fi; }
for C in 32 40 64; do log "C$C low-point layout: $(low_layout $C) (fast client TPS tp8=$(grep -ho "TPS=[0-9.]*" "$RUNS/fast_sweep-tp8-c${C}_C${C}/summary.txt" 2>/dev/null | head -1) 2xTP4=$(grep -ho "TPS=[0-9.]*" "$RUNS/fast_tp4x2-c${C}-base_C${C}/summary.txt" 2>/dev/null | head -1))"; done
run_point 32  both 613  $(low_layout 32)
run_point 40  both 613  $(low_layout 40)
run_point 64  both 613  $(low_layout 64)
run_point 128 perf 613  high
run_point 256 perf 1226 high
run_point 384 perf 1226 high
run_point 512 both 2452 high
cleanup; log "FULL runs done"
