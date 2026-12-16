#!/usr/bin/env bash
# One command that collects everything we need to compare this node with ours, step by step, when the
# DeepSeek-R1 results come out lower than ours. About an hour; the GPUs must be idle. In order:
#   1. node and GPU state: driver packages, OS, CPU, NUMA, kernel command line, GPU firmware, power cap, links,
#      error counters, the vLLM image's digest, and every model file checked against Hugging Face (model_check.py);
#   2. scripts/node_check.sh: GPU-to-GPU collectives, GEMM, memory, host-to-GPU and CPU speed (1 minute);
#   3. a performance-only Offline run: the guide's dp8 server and client (results/offline_dp8_diag/), while it
#      records every 5 s each GPU's queue (running and waiting requests, KV cache use, tokens) and each GPU's
#      power, clocks, temperatures and throttling, plus two 30-step kernel profiles of all 8 GPUs, one at
#      3,500 running requests (high load) and one at 1,000 (low load), and the top CPU users at high load;
#   4. after the run: the GPUs' throttle counters, the kernel log, and the logs and result summaries of earlier
#      runs of the guide in this folder (previous_runs/);
#   5. scripts/diagnose_report.py: a summary next to our reference run (diagnose_reference/).
# Everything goes to logs/diagnose_<host>_<time>/, packed into logs/diagnose_<host>_<time>.tar.gz to send us.
# The profiler slows the profiled seconds a little, so this run's throughput is not a submission number.
#
# Usage (after ./scripts/download_model.sh, with the same MODEL_HOST and DATA_DIR as the benchmark):
#   ./scripts/diagnose.sh
set -euo pipefail

SETUPS=$(cd "$(dirname "$0")/.." && pwd)
H=$(hostname -s)
OUT=$SETUPS/logs/diagnose_${H}_$(date +%Y%m%d_%H%M%S)
PORT=8000
HIGH=${HIGH:-3500}   # running requests at which the high-load profile starts
LOW=${LOW:-1000}     # and the low-load one
IMAGE=$(sed -n 's/^IMAGE=//p' "$SETUPS/scripts/run_benchmark.sh" | head -1)   # the benchmark's vLLM image
mkdir -p "$OUT/profiles"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/diagnose.log"; }
section() { local t=$1; shift; echo; echo "=== $t"; "$@" 2>&1 || true; }
# amd-smi and rocm-smi from the vLLM image, so every node uses the same tool version (a host's own amd-smi can
# be missing or not match its driver).
smi() { docker run --rm --name "dsr1-smi-$$-$RANDOM" --device /dev/kfd --device /dev/dri --group-add video --entrypoint "$1" "$IMAGE" "${@:2}"; }
smi_retry() { local o; o=$(smi "$@" 2>&1); [[ -n "$o" ]] || o=$(smi "$@" 2>&1); echo "$o"; }   # a query can come back empty once
BENCH= MONITOR=dsr1-gpu-monitor
cleanup_diag() {   # also on Ctrl+C: stop the run (its own cleanup removes the server) and the GPU monitor
  if [[ -n "$BENCH" ]] && kill -0 "$BENCH" 2> /dev/null; then kill -TERM "$BENCH" 2> /dev/null; wait "$BENCH" 2> /dev/null; fi
  docker rm -f "$MONITOR" > /dev/null 2>&1 || true
}
trap cleanup_diag EXIT

if docker ps --format '{{.Names}}' | grep -qx dsr1-vllm; then
  echo "dsr1-vllm is running; stop it first (this needs idle GPUs): docker rm -f dsr1-vllm" >&2
  exit 1
fi
log "Diagnosis of $H; results in $OUT (about an hour)"
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker pull "$IMAGE"

# ---------------------------------------------------------------------------
# 1. Node and GPU state
# ---------------------------------------------------------------------------
log "1/5 Recording the node and GPU state"
{
  section "date" date -u +%FT%TZ
  section "uname" uname -a
  section "os" sh -c 'grep PRETTY_NAME /etc/os-release'
  section "amdgpu driver" cat /sys/module/amdgpu/version
  section "kernel command line" cat /proc/cmdline
  section "numa_balancing" cat /proc/sys/kernel/numa_balancing
  section "transparent hugepages" cat /sys/kernel/mm/transparent_hugepage/enabled
  section "cpu frequency governor" cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
  section "lscpu" lscpu
  section "memory" free -g
  section "gpu pci ids" sh -c 'lspci -nn -d 1002: | grep -E "1002:74"'
  section "gpu numa nodes" sh -c 'for d in /sys/class/drm/card*/device; do [ "$(cat $d/vendor 2>/dev/null)" = 0x1002 ] && echo "$(basename "$(dirname "$d")") $(cat $d/device) numa_node $(cat $d/numa_node)"; done'
  section "host packages" sh -c 'dpkg-query -W -f="\${Package} \${Version}\n" amdgpu-dkms amdgpu-dkms-firmware rocm-core 2>/dev/null || rpm -q amdgpu-dkms amdgpu-dkms-firmware rocm-core'
  section "containers at start" docker ps --format '{{.Names}} {{.Image}}'
  section "docker" docker version --format '{{.Server.Version}}'
  section "vllm image" docker image inspect --format '{{range .RepoDigests}}{{.}} {{end}}{{.Id}}' "$IMAGE"
  section "host amd-smi" amd-smi version
  section "amd-smi version" smi_retry amd-smi version
  section "amd-smi static" smi_retry amd-smi static
  section "amd-smi partition" smi_retry amd-smi static -p
  section "gpu use at start" smi_retry amd-smi monitor -v -u -w 1 -W 1
  section "amd-smi firmware" smi_retry amd-smi firmware
  section "amd-smi xgmi" smi_retry amd-smi xgmi
  section "amd-smi metric (pcie, ecc, xgmi errors)" smi_retry amd-smi metric -P -e -x
  section "rocm-smi topology" smi_retry rocm-smi --showtopo
  section "rccl topology file" sh -c 'f=${NCCL_TOPO_FILE:-}; if [ -z "$f" ]; then echo none; else echo "$f sha256 $(sha256sum "$f" | cut -c1-64)"; grep -oE "<xgmi [^>]*count=\"[0-9]+\"" "$f" | grep -oE "count=\"[0-9]+\"" | sort | uniq -c; fi'
} > "$OUT/state.txt" 2>&1

# The model folder the benchmark uses (same defaults as run_benchmark.sh), checked file by file against Hugging Face.
MODEL_DIR=${MODEL_HOST:-${DATA_DIR:-$SETUPS/data}/DeepSeek-R1}
log "1/5 Checking every model file in $MODEL_DIR against Hugging Face (sha256; a few minutes)"
python3 "$SETUPS/scripts/model_check.py" "$MODEL_DIR" "$OUT/model_check.json" > "$OUT/model_check.txt" 2>&1 ||
  log "The model folder does not match deepseek-ai/DeepSeek-R1 at our revision; see model_check.txt"
cp "${DATA_DIR:-$SETUPS/data}/model_verified.txt" "$OUT/" 2> /dev/null || true

# ---------------------------------------------------------------------------
# 2. Node check
# ---------------------------------------------------------------------------
log "2/5 Node check (about 1 minute)"
NODE_CHECK_LOG=$OUT/node_check.log "$SETUPS/scripts/node_check.sh" > /dev/null 2>&1 ||
  log "node_check.sh failed; see $OUT/node_check.log.rccl"

# ---------------------------------------------------------------------------
# 3. Performance-only Offline run with per-GPU queue sampling, GPU telemetry and two kernel profiles
# ---------------------------------------------------------------------------
log "3/5 Offline run with monitoring and profiling (about 35 minutes: server start, then 4,388 requests)"
START_UTC="$(date -u '+%F %T') UTC"
smi amd-smi metric -v > "$OUT/throttle_before.txt" 2>&1 || true
docker rm -f "$MONITOR" > /dev/null 2>&1 || true
VIOL=-V   # throttle columns; virtual-function GPUs (e.g. Azure VMs) reject -V
smi amd-smi monitor -p -t -u -m -V -w 1 -W 1 > /dev/null 2>&1 || VIOL=
docker run -d --name "$MONITOR" --device /dev/kfd --device /dev/dri --group-add video --entrypoint amd-smi "$IMAGE" \
  monitor -p -t -u -m $VIOL -w 5 > /dev/null
PROFILE_DIR=$OUT/profiles TAG_SUFFIX=_diag ACCURACY=0 SERVER=dp8 KEEP_SERVER=0 \
  "$SETUPS/scripts/run_benchmark.sh" > "$OUT/run_benchmark.log" 2>&1 &
BENCH=$!

profile() {  # $1 = window name: 30 engine steps of all 8 GPUs, then the traces are moved to profiles/$1/
  local n0 n
  n0=$(find "$OUT/profiles" -maxdepth 1 -name '*.pt.trace.json*' | wc -l)
  curl -s -m 30 -X POST "localhost:$PORT/start_profile" > /dev/null || true
  sleep 20
  curl -s -m 120 -X POST "localhost:$PORT/stop_profile" > /dev/null || true
  for _ in $(seq 60); do   # wait for 8 traces, then for their sizes to settle
    n=$(find "$OUT/profiles" -maxdepth 1 -name '*.pt.trace.json*' | wc -l)
    (( n - n0 >= 8 )) && break
    sleep 5
  done
  sleep 10
  mkdir -p "$OUT/profiles/$1"
  find "$OUT/profiles" -maxdepth 1 -name '*.pt.trace.json*' -exec mv {} "$OUT/profiles/$1/" \;
  echo "[$(date +%H:%M:%S)] profile $1: $(ls "$OUT/profiles/$1" | wc -l) traces" >> "$OUT/diagnose.log"
}

# Every 5 s: each GPU's (engine's) queue metrics, as "epoch line" rows. Profiles start at HIGH and LOW running
# requests once all requests are admitted (waiting 0), so both nodes are profiled at the same load.
started=0 high=0 low=0 PROF=
while kill -0 $BENCH 2> /dev/null; do
  m=$(curl -s -m 4 "localhost:$PORT/metrics" || true)
  if [[ -n "$m" ]]; then
    now=$(date +%s.%N)
    grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions|generation_tokens|prompt_tokens|spec_decode_num_accepted_tokens|spec_decode_num_draft_tokens|spec_decode_num_drafts)(_total)?\{' <<< "$m" \
      | sed "s/^/$now /" >> "$OUT/queue_metrics.log" || true
    read -r run waiting < <(awk '/^vllm:num_requests_running\{/ { r += $NF } /^vllm:num_requests_waiting\{/ { w += $NF } END { printf "%d %d\n", r, w }' <<< "$m")
    (( run >= LOW )) && started=1
    if (( started && ! high && waiting == 0 && run > 0 && run <= HIGH )); then
      high=1; log "High-load profile ($run running)"
      { date -u +%FT%TZ; uptime; nproc; echo "=== vmstat"; vmstat 1 4; echo "=== processes"; top -b -c -w 250 -n 1 -o %CPU | head -60
        echo "=== threads"; top -b -H -w 250 -n 1 -o %CPU | head -45; } > "$OUT/cpu_top.txt" 2>&1 || true
      echo "$m" > "$OUT/metrics_at_high.txt"
      if [[ -n "$PROF" ]]; then wait "$PROF" 2> /dev/null || true; fi
      profile high & PROF=$!
    elif (( started && high && ! low && waiting == 0 && run > 0 && run <= LOW )); then
      low=1; log "Low-load profile ($run running)"
      if [[ -n "$PROF" ]]; then wait "$PROF" 2> /dev/null || true; fi
      profile low & PROF=$!
    fi
  fi
  sleep 5
done
set +e
wait $BENCH; rc=$?
if [[ -n "$PROF" ]]; then wait "$PROF" 2> /dev/null; fi
set -e
docker logs "$MONITOR" > "$OUT/gpu_monitor.log" 2>&1 || true
docker rm -f "$MONITOR" > /dev/null 2>&1 || true
BENCH=
log "The run finished (exit $rc)"

# ---------------------------------------------------------------------------
# 4. Throttle counters, kernel log, run files
# ---------------------------------------------------------------------------
log "4/5 Collecting the throttle counters, kernel log and run files"
smi amd-smi metric -v > "$OUT/throttle_after.txt" 2>&1 || true
{ sudo -n journalctl -k --since "$START_UTC" --no-pager 2> /dev/null || (sudo -n dmesg -T 2> /dev/null | tail -n 5000) ||
  journalctl -k --since "$START_UTC" --no-pager 2> /dev/null || echo "(kernel log not readable: no sudo)"; } > "$OUT/kernel_log.txt"
grep -iE 'amdgpu|xgmi|ras|aer|fault|timeout|reset|hung|mce' "$OUT/kernel_log.txt" > "$OUT/kernel_log_gpu.txt" || true
mkdir -p "$OUT/results"
R=$SETUPS/results/offline_dp8_diag
for f in report.txt performance/result_summary.json metrics/final_snapshot.json server_configs/servers.json; do
  [[ -f "$R/$f" ]] && cp "$R/$f" "$OUT/results/"
done
srv=$(ls -t "$SETUPS"/logs/vllm_server_offline_dp8_diag_*.log 2> /dev/null | head -1 || true)
cli=$(ls -t "$SETUPS"/logs/deepseek_r1_offline_dp8_diag_*.log 2> /dev/null | head -1 || true)
[[ -n "$srv" ]] && cp "$srv" "$OUT/vllm_server.log"
[[ -n "$cli" ]] && cp "$cli" "$OUT/client.log"
# Earlier runs of the guide in this folder: server and client logs, server records, result summaries.
P=$OUT/previous_runs
mkdir -p "$P"
for f in "$SETUPS"/logs/vllm_server_*.log "$SETUPS"/logs/deepseek_r1_*.log "$SETUPS"/logs/servers_*.json; do
  [[ -f "$f" && "$f" != *_diag_* ]] && cp "$f" "$P/"
done
for d in "$SETUPS"/results/*/; do
  t=$(basename "$d"); [[ "$t" == *_diag ]] && continue
  for f in report.txt performance/result_summary.json server_configs/servers.json accuracy/accuracy_results.json; do
    [[ -f "$d$f" ]] && { mkdir -p "$P/results/$t"; cp "$d$f" "$P/results/$t/"; }
  done
done
log "Earlier runs found: $(ls "$P"/vllm_server_*.log 2> /dev/null | wc -l) server logs, $(ls -d "$P"/results/*/ 2> /dev/null | wc -l) result folders"

# ---------------------------------------------------------------------------
# 5. Report and archive
# ---------------------------------------------------------------------------
log "5/5 Report"
python3 "$SETUPS/scripts/diagnose_report.py" "$OUT" | tee "$OUT/summary_console.txt" || log "diagnose_report.py failed"
tar -czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
log "Done. Send us $OUT.tar.gz ($(du -h "$OUT.tar.gz" | cut -f1))"
