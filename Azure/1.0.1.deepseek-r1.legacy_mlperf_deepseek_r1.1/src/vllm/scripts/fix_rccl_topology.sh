#!/usr/bin/env bash
# Checks how RCCL (the library that moves data between GPUs) sees the links between this node's 8 GPUs and, if
# it overrates them, writes a corrected topology file for it.
#
# On some VMs (seen on Azure, where the GPUs are SR-IOV virtual functions, PCI ID 1002:74b5), RCCL reads each
# GPU pair's XGMI link as 65 links: it computes 3,120 GB/s per pair instead of 48 GB/s, plans 4 channels instead
# of 56, and the all-gather/reduce-scatter that the dp8 server runs at every MoE layer become about 7 times
# slower (Offline about 7,200 instead of 11,900 tokens/s). The corrected file is RCCL's own topology of this node
# with every XGMI link count set to 1, as RCCL reads it on bare-metal MI300X; nothing else changes.
#
# Steps (about 2 minutes, GPUs idle): 1. start RCCL on the 8 GPUs once and save the topology it detects;
# 2. if any XGMI link count is not 1, write rccl_topo.xml (in this folder) with the counts set to 1;
# 3. run scripts/node_check.sh with that file, to show the link speed, channels and transfer times against ours.
#
# Usage:  ./scripts/fix_rccl_topology.sh
#         export NCCL_TOPO_FILE=$PWD/rccl_topo.xml     # only if step 2 wrote it; then run_benchmark.sh,
#                                                     # run_pareto.sh and diagnose.sh pass it to the server
#         FROM=/path/to/topology.xml ./scripts/fix_rccl_topology.sh   # fix a saved topology instead (testing)
set -euo pipefail

SETUPS=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=$(sed -n 's/^IMAGE=//p' "$SETUPS/scripts/run_benchmark.sh" | head -1)
OUT=$SETUPS/rccl_topo.xml
W=$SETUPS/logs/rccl_topo_$(date +%Y%m%d_%H%M%S)
mkdir -p "$W" && chmod 777 "$W"   # the container writes the topology as root
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [[ -z "${FROM:-}" ]]; then
  if docker ps --format '{{.Names}}' | grep -qx dsr1-vllm; then
    echo "dsr1-vllm is running; stop it first (this needs idle GPUs): docker rm -f dsr1-vllm" >&2
    exit 1
  fi
  docker image inspect "$IMAGE" > /dev/null 2>&1 || docker pull "$IMAGE"
  cat > "$W/rccl_init.py" <<'PY'
import os, torch, torch.distributed as dist
dist.init_process_group("nccl")
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
x = torch.ones(1 << 20, device="cuda")
dist.all_reduce(x)
torch.cuda.synchronize()
dist.destroy_process_group()
PY
  log "1/3 Starting RCCL on the 8 GPUs once to save the topology it detects"
  # Without a topology file, even if NCCL_TOPO_FILE is set in this shell: this step must see what RCCL detects.
  docker run --rm --name dsr1-rccl-detect --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined --shm-size 16g -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,GRAPH \
    -e NCCL_TOPO_DUMP_FILE=/out/detected.xml -v "$W:/out" --entrypoint torchrun "$IMAGE" \
    --nproc_per_node 8 /out/rccl_init.py > "$W/detect.log" 2>&1 || { tail -n 20 "$W/detect.log" >&2; exit 1; }
  FROM=$W/detected.xml
  log "    RCCL computes $(grep -m1 -oE 'maxBw [0-9.]+' "$W/detect.log" | cut -d' ' -f2) GB/s per GPU pair and plans" \
      "$(grep -m1 -oE 'Channel 00/[0-9]+' "$W/detect.log" | cut -d/ -f2) channels (bare-metal MI300X: 48 GB/s, 56 channels)"
fi
[[ -f "$FROM" ]] || { echo "No topology file at $FROM" >&2; exit 1; }

log "2/3 Checking the XGMI link counts in $FROM"
result=$(python3 - "$FROM" "$OUT" <<'PY'
import re, sys
src, out = sys.argv[1], sys.argv[2]
text = open(src).read()
counts = re.findall(r'<xgmi [^>]*count="(\d+)"', text)
if not counts:
    print("none"); sys.exit()
wrong = [c for c in counts if c != "1"]
if not wrong:
    print(f"ok {len(counts)}"); sys.exit()
open(out, "w").write(re.sub(r'(<xgmi [^>]*count=")\d+(")', r"\g<1>1\g<2>", text))
print(f"fixed {len(counts)} {','.join(sorted(set(wrong)))}")
PY
)
case $result in
  none)  echo "    RCCL found no XGMI links in its topology; this script fixes only the link count. Send us $W." >&2; exit 1 ;;
  ok*)   log "    All ${result#ok } XGMI link counts are 1: RCCL reads the links correctly, so no topology file is needed."
         log "    (Leave NCCL_TOPO_FILE unset.)"; exit 0 ;;
  fixed*) set -- $result
         log "    $2 XGMI links had count $3; wrote $OUT with every count set to 1" ;;
esac

log "3/3 Node check with the corrected topology (about 1 minute)"
NCCL_TOPO_FILE=$OUT "$SETUPS/scripts/node_check.sh" | grep -E '^RCCL|^all_gather 1024|^reduce_scatter 1024|^all_reduce|^Saved' || true
echo
echo "To use it for the benchmark (run_benchmark.sh, run_pareto.sh, diagnose.sh), first run:"
echo "  export NCCL_TOPO_FILE=$OUT"
