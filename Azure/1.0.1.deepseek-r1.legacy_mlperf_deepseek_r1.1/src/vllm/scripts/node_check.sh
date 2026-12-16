#!/usr/bin/env bash
# Quick check of this node's GPUs, GPU-to-GPU links and host, next to our node's results. Use it when the
# benchmark comes out lower than our numbers: it runs scripts/node_check.py on all 8 GPUs inside the same vLLM
# image as run_benchmark.sh (about 1 minute; the GPUs must be idle) and also records the GPU driver, the CPU,
# NUMA auto-balancing, the GPUs' PCI IDs and the transport RCCL picked between GPUs.
#
# Usage:  ./scripts/node_check.sh        # prints the results and saves them in logs/node_check_<time>.log
set -euo pipefail

SETUPS=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=$(sed -n 's/^IMAGE=//p' "$SETUPS/scripts/run_benchmark.sh" | head -1)
NAME=dsr1-node-check
mkdir -p "$SETUPS/logs"
LOG=${NODE_CHECK_LOG:-$SETUPS/logs/node_check_$(date +%Y%m%d_%H%M%S).log}   # diagnose.sh sets NODE_CHECK_LOG

if docker ps --format '{{.Names}}' | grep -qx dsr1-vllm; then
  echo "dsr1-vllm is running; stop it first (the check needs idle GPUs): docker rm -f dsr1-vllm" >&2
  exit 1
fi
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker pull "$IMAGE"
docker rm -f "$NAME" > /dev/null 2>&1 || true
topo_args=()   # the same RCCL topology file as the benchmark, if one is set (scripts/fix_rccl_topology.sh)
if [[ -n "${NCCL_TOPO_FILE:-}" ]]; then
  [[ -f "$NCCL_TOPO_FILE" ]] || { echo "NCCL_TOPO_FILE=$NCCL_TOPO_FILE is not a file" >&2; exit 1; }
  topo_args=(-e NCCL_TOPO_FILE=/rccl_topo.xml -v "$(realpath "$NCCL_TOPO_FILE"):/rccl_topo.xml:ro")
fi

{
  echo "host:   $(hostname), kernel $(uname -r), amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null || echo '?')"
  echo "CPU:    $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) CPUs, $(lscpu | sed -n 's/^NUMA node(s): *//p') NUMA node(s)"
  echo "kernel.numa_balancing: $(cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo '?') (ours: 0; AMD's ROCm tuning guide recommends 0)"
  echo "GPU PCI IDs: $( (lspci -nn -d 1002: 2>/dev/null || true) | grep -oE '1002:74[0-9a-f]{2}' | sort | uniq -c | xargs) (ours: 8 1002:74a1)"
} | tee "$LOG"

echo "Running the check in $IMAGE (about 1 minute)..."
if ! docker run --rm --name "$NAME" --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined --shm-size 16g -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,GRAPH "${topo_args[@]}" \
    -v "$SETUPS/scripts/node_check.py:/node_check.py:ro" --entrypoint torchrun "$IMAGE" \
    --nproc_per_node 8 /node_check.py > "$LOG.rccl" 2>&1; then
  tail -n 30 "$LOG.rccl" >&2
  echo "The check failed; full output in $LOG.rccl" >&2
  exit 1
fi

{
  echo "RCCL:   $(grep -m1 -oE 'RCCL version : [^ ]+' "$LOG.rccl" || echo 'version ?'); transports between GPUs: $(grep -oE 'via (P2P/[A-Za-z/ ]+pointer|P2P/[A-Za-z]+|SHM[A-Za-z/]*|NET/[A-Za-z]+)' "$LOG.rccl" | sort | uniq -c | xargs) (ours: all P2P/IPC)"
  echo "RCCL topology: link speed per GPU pair $(grep -m1 -oE 'maxBw [0-9.]+' "$LOG.rccl" | cut -d' ' -f2) GB/s, $(grep -m1 -oE 'Channel 00/[0-9]+' "$LOG.rccl" | cut -d/ -f2) channels$(grep -q 'Loading topology file' "$LOG.rccl" && echo ', from NCCL_TOPO_FILE') (ours: 48 GB/s, 56 channels)"
  sed -n '/^torch /,$p' "$LOG.rccl" | grep -vE 'NCCL INFO|Warning|warn'
} | tee -a "$LOG"
echo "Saved: $LOG (RCCL output: $LOG.rccl)"
