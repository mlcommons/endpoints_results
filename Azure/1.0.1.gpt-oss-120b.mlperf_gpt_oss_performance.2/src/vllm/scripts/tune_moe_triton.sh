#!/usr/bin/env bash
# Tune vLLM's Triton fused-MoE kernel config for GPT-OSS-120B (w-fp8-a-fp8) on
# 8xMI300X, using vLLM's own benchmarks/kernels/benchmark_moe.py.
#
# Without a tuned config vLLM logs "Using default MoE config. Performance might
# be sub-optimal!" because it ships no file for this shape on MI300X:
#   E=128,N=2880,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8.json
# This script generates that file into $OUT_DIR. The shape depends on the
# tensor-parallel size of the vLLM server: each GPU holds N = 2880/TP of every
# expert, so TP=8 servers need their own E=128,N=360 file (TP=8 below). run_benchmark.sh mounts
# $OUT_DIR and sets VLLM_TUNED_CONFIG_FOLDER, so vLLM picks it up automatically.
#
# Tuning only picks kernel tile sizes, so it does not change numerical results.
#
# Usage:
#   ./tune_moe_triton.sh                          # default batch sizes (several hours)
#   BATCH_SIZES="256 1024" ./tune_moe_triton.sh   # tune only these M values
#   TP=8 ./tune_moe_triton.sh                     # config for TP8 servers (N=360)
#
# Batch sizes are the number of tokens per MoE call (M). At runtime vLLM uses the
# tuned entry whose M is closest to the actual M. In this workload M is ~250 for
# pure decode steps and up to max-num-batched-tokens (65536) for steps that mix
# in chunked prefill. Each batch size takes roughly an hour on one GPU (~3000
# configs at ~1 config/s for M=256; larger M is slower per config). Ray spreads
# batch sizes across the 8 GPUs, so the GPUs must be idle.
set -euo pipefail

SETUPS=$(cd "$(dirname "$0")/.." && pwd)
DATA_DIR=${DATA_DIR:-$SETUPS/data}
OUT_DIR=$SETUPS/moe_configs
LOG_DIR=$SETUPS/logs
IMAGE=vllm/vllm-openai-rocm:v0.31.0                           # must match run_benchmark.sh
MODEL_HOST=${MODEL_HOST:-$DATA_DIR/gpt-oss-120b-w-fp8-a-fp8-attn-fp8}  # only config.json is read
MODEL=/models/$(basename "$MODEL_HOST")
CONTAINER=gpt-oss-moe-tune
TP=${TP:-1}                                                   # tensor-parallel size of the servers to tune for
BATCH_SIZES=${BATCH_SIZES:-"64 128 256 512 1024 2048 4096 8192 16384 32768 65536"}

TS=$(date +%Y%m%d_%H%M%S)
LOG=$LOG_DIR/tune_moe_triton_$TS.log
mkdir -p "$OUT_DIR" "$LOG_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }

if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  log "Removing existing container $CONTAINER"
  docker rm -f "$CONTAINER" > /dev/null
fi
if docker ps --format '{{.Names}}' | grep -q '^gpt-oss-vllm'; then
  log "vLLM benchmark containers are running; tuning needs all GPUs idle." >&2
  exit 1
fi

trap 'docker rm -f "$CONTAINER" > /dev/null 2>&1 || true' EXIT

# Workarounds for benchmark_moe.py in this image:
# - Ray is not installed, so install it in the container.
# - Don't set HIP_VISIBLE_DEVICES: benchmark_moe.py turns it into
#   ROCR_VISIBLE_DEVICES, which current Ray rejects at startup. Ray assigns one
#   GPU per worker by itself.
# - The tuner hardcodes torch.float8_e4m3fn, but MI300X (gfx942) uses
#   float8_e4m3fnuz, so the kernel doesn't treat the run as fp8 and asserts.
#   Use the platform's FP8_DTYPE instead.
log "Tuning TP$TP (N=$((2880 / TP))), batch sizes: $BATCH_SIZES (log: $LOG)"
docker run --name "$CONTAINER" \
  --network host --ipc host \
  --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --shm-size 64g \
  -v "$MODEL_HOST":"$MODEL":ro \
  -v "$OUT_DIR":/out \
  --entrypoint bash "$IMAGE" -c "
    set -e
    pip install -q 'ray[default]'
    cd /app/vllm/benchmarks/kernels
    sed -i 's/quant_dtype = torch.float8_e4m3fn\$/quant_dtype = FP8_DTYPE/' benchmark_moe.py
    grep -q 'quant_dtype = FP8_DTYPE' benchmark_moe.py
    python3 benchmark_moe.py --model $MODEL --tp-size $TP --dtype fp8_w8a8 \
      --tune --batch-size $BATCH_SIZES --save-dir /out
  " 2>&1 | tee "$LOG"

log "Tuned configs in $OUT_DIR:"
ls -l "$OUT_DIR"
