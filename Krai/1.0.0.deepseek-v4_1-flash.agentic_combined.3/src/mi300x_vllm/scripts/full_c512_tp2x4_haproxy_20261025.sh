#!/usr/bin/env bash
# Full C512 submission run on the layout chosen in docs/c512_layout_test_plan_20261025.md (fast arm b1: 6442 client TPS):
# 4x TP2 replicas + HAProxy load-aware sticky router (ROUTER=haproxy), FULL_DECODE_ONLY, --max-num-seqs 192 (non-binding,
# keeps every engine far below the ~205-running hang), gpu-mem 0.95. --mode both, 2452 trajectories (H200 pattern).
# Finalizing into the r1.2 submission tree is a separate step, done after the run has been checked.
set -uo pipefail
REPO=/home/hasith/MLperf_Endpoints; RUNS=/mnt/llm_data/krai/mlperf/runs; OUT=/mnt/llm_data/krai/mlperf/sweeps/20261025
TAG=full-c512-tp2x4-haproxy
log() { echo "[$(date -u +%FT%TZ)] [full512] $*" | tee -a "$OUT/full512.log"; }
cleanup() { for c in $(docker ps -a --format '{{.Names}}' | grep -E '^vllm-fast(-[0-9]+|-router)?$'); do docker rm -f "$c" >/dev/null 2>&1; done; }
export SWEBENCH_SERVICE_AUTH_TOKEN="${SWEBENCH_SERVICE_AUTH_TOKEN:-$(cat /home/kasun/dsv41/.swebench_token 2>/dev/null)}"
[ -n "$SWEBENCH_SERVICE_AUTH_TOKEN" ] || { log "FAIL: no SWE-bench token"; exit 1; }
curl -sf -m 5 http://localhost:18080/health >/dev/null || { log "FAIL: SWE-bench service /health not answering"; exit 1; }
FROZEN=$(awk '/^tag:/{print $2}' "$REPO/docker/frozen.lock")
cleanup
log "$TAG start: both, 2452 trajectories, 4x TP2 + haproxy, FULL_DECODE_ONLY, mns 192, gpu-mem 0.95, $FROZEN"
GPUS=0,1,2,3,4,5,6,7 IMAGE="$FROZEN" CLIENT_TIMEOUT=28800 ROUTER=haproxy \
  bash "$REPO/scripts/fast_bench.sh" "$TAG" -c 512 --no-patches --replicas 4 \
  --server-arg --gpu-memory-utilization --server-arg 0.95 --server-arg --max-num-seqs --server-arg 192 \
  --server-arg --compilation-config --server-arg '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --template "$REPO/templates/bench_config.yaml.template" --mode both --trajectories 2452 \
  --note "FULL C512 both, 4x TP2 replicas + haproxy leastconn sticky router, FULL_DECODE_ONLY, mns 192, gpu-mem 0.95, 2452 trajectories" \
  >> "$OUT/$TAG.out" 2>&1 || log "fast_bench $TAG returned non-zero"
D="$RUNS/fast_${TAG}_C512"
grep -h "client:\|steady" "$D/summary.txt" 2>/dev/null | sed "s/^/[full512] /" | tee -a "$OUT/full512.log"
grep -a "^Total samples failed\|^Total samples dropped" "$D/report.txt" 2>/dev/null | sed "s/^/[full512] /" | tee -a "$OUT/full512.log"
log "router: $(awk '{print $3, $4}' "$D/server_configs/haproxy_router.log" 2>/dev/null | grep -E '^r[0-9]' | sort | uniq -c | tr '\n' ' ')"
log "hang check: $(python3 -I "$REPO/scripts/hang_verdict.py" "$D" 200 | tr '\n' ' ')"
cleanup
log "done"
