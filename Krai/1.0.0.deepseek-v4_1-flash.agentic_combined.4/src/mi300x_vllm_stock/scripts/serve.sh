#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash with vLLM on MI300X.
#
#   GPUSET=0-3 PORT=8000 ./serve.sh   # development: one TP4 replica on a GPU quartet
#   GPUSET=4-7 PORT=8001 ./serve.sh   # the other quartet
#   GPUSET=0-7 PORT=8000 ./serve.sh   # official: two TP4 replicas on all 8 GPUs, as two
#                                     # containers NAME-r0 (GPUs 0-3, :PORT+101) and NAME-r1
#                                     # (GPUs 4-7, :PORT+102) behind an nginx router on :PORT
#                                     # that pins each conversation to one replica
#   GPUSET=0-7 LAYOUT=tp2x4 ./serve.sh  # official: four TP2 replicas on the GPU pairs (NAME-r0..r3,
#                                       # :PORT+101..104) behind the router, Hasith's r1.2 C512 layout
#   GPUSET=0-7 LAYOUT=tp8ep ./serve.sh  # official: one TP8 replica with expert parallelism,
#                                       # the H200 submission's low-concurrency layout
#   GPUSET=0-7 LAYOUT=tp8 ./serve.sh    # one TP8 replica without expert parallelism,
#                                       # InferenceX's validated MI300X TP8 arm
#
# At TP8 the Engram tables fit beside the weights and stay on the GPU, as in
# InferenceX's TP8 arm; at TP4 they go to pinned host memory.
#
#   MAX_NUM_SEQS=1024     per-replica request cap (default 128, the InferenceX recipe);
#                         high-concurrency points need it raised
#   TRACE_DIR=/path       mount a host directory at /traces (for --profiler-config);
#                         replica rN of the 8-GPU layout gets TRACE_DIR/rN
#   EXTRA_ARGS='...'      extra vllm serve flags, appended verbatim
#   IMAGE=...             vLLM image (default: the InferenceX-validated nightly by digest)
#   REPLAY=on             bounded SWA replay on (default off, as in the InferenceX recipe)
#   SPEC_CONFIG='{...}'   speculative config JSON (default: DSpark k=5, the recipe's)
#   MAX_MODEL_LEN=N       default 1048576
#   GPU_MEM=f             --gpu-memory-utilization (default 0.9; four TP2 replicas need 0.95)
#   ROUTER=haproxy        8-GPU router: sticky least-loaded HAProxy instead of nginx hash split
#   NUMA=1                pin each replica's CPUs and memory to its GPUs' socket
#   RUST_FRONTEND=0       Python API server instead of the Rust frontend (default 1)
#   EXTRA_ENV='K=V ...'   extra container environment
#   GRAPH_MODE=FULL_AND_PIECEWISE  CUDA graph mode (default FULL_DECODE_ONLY); piecewise needs BREAKABLE=1
#   BREAKABLE=1           VLLM_USE_BREAKABLE_CUDAGRAPH (default 0)
#   EXTRA_MOUNTS='host:ctr[:ro] ...'  extra bind mounts, e.g. a patched source file over the image's
#   TRITON_CACHE=dir|off  persistent Triton kernel cache (default /mnt/llm_data/krai/kasun/triton_cache);
#                         off = no cache mount, as the 21-22 Oct baseline ran
#   DRY_RUN=1             print the docker command for one replica and exit
#
# Official points must engage every provisioned accelerator (rules §4.5.3): with
# 8 MI300X and a TP4 replica that is two replicas. vLLM's own data parallelism
# (--data-parallel-size 2) does not start on this build: the AITER MXFP4 MoE backend
# rejects the DP deployment configuration. So the replicas are independent servers,
# as in Hasith's TP4x2 runs, and the router splits conversations between them by the
# client's X-Session-ID, keeping every turn on the replica that holds its prefix cache.
#
# Server flags follow InferenceX's validated MI300X AgentX recipe (TP4 arm of
# dsv41flash/vllm/mi300x-fp4-mtp/agentic.yaml): AITER MoE, native DSpark k=5 with
# real block verification, Engram tables in pinned host memory, full-decode CUDA
# graphs only (piecewise capture segfaults on gfx942), replay clamp off.
set -euo pipefail

GPUSET=${GPUSET:-0-3}
PORT=${PORT:-8000}
NAME=${NAME:-dsv41-${USER}-gpu${GPUSET}}
IMAGE=${IMAGE:-vllm/vllm-openai-rocm:nightly-rocm100-5555a2d8f7116b2b4877f66516f4128176cf722a@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82}
SPEC_CONFIG=${SPEC_CONFIG:-'{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'}
MODEL_DIR=/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash
HERE=$(cd "$(dirname "$0")" && pwd)
LOG_DIR=${LOG_DIR:-$HERE/logs}

# Host GPU index -> PCI bus, as rocm-smi --showbus lists them on xe9680-3.
BUSES=(1b 3d 4e 5f 9d bd cd dd)
mkdir -p "$LOG_DIR"

if [ "$GPUSET" = 0-7 ] && { [ "${LAYOUT:-dp2}" = dp2 ] || [ "${LAYOUT:-dp2}" = tp2x4 ]; }; then
  # Independent replicas started in parallel by this script, then the router:
  # dp2 = two TP4 replicas on the quartets, tp2x4 = four TP2 replicas on the pairs.
  if [ "${LAYOUT:-dp2}" = tp2x4 ]; then sets=(0-1 2-3 4-5 6-7); else sets=(0-3 4-7); fi
  pids=(); names=()
  for r in "${!sets[@]}"; do
    trace=""; if [ -n "${TRACE_DIR:-}" ]; then trace=$TRACE_DIR/r$r; fi
    GPUSET=${sets[$r]} PORT=$((PORT + 101 + r)) NAME=$NAME-r$r TRACE_DIR=$trace "$0" &
    pids+=($!); names+=("$NAME-r$r")
  done
  REPLICAS=${#sets[@]} "$HERE/start_router.sh" "$NAME" "$PORT"
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if [ "$status" -ne 0 ]; then
    echo "a replica failed to start; removing all" >&2
    docker rm -f "${names[@]}" "$NAME-router" >/dev/null 2>&1
    exit 1
  fi
  curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "router not answering on :$PORT" >&2; exit 1; }
  echo "ready: http://localhost:$PORT  (${#sets[@]} replicas behind the router)"
  exit 0
fi

TP=4; ENGRAM_OFFLOAD=true; EP_ARGS=()
case "$GPUSET" in
  0-1) IDX=(0 1); TP=2 ;;
  2-3) IDX=(2 3); TP=2 ;;
  4-5) IDX=(4 5); TP=2 ;;
  6-7) IDX=(6 7); TP=2 ;;
  0-3) IDX=(0 1 2 3) ;;
  4-7) IDX=(4 5 6 7) ;;
  0-7) IDX=(0 1 2 3 4 5 6 7)
       case "$LAYOUT" in
         tp8)   TP=8; ENGRAM_OFFLOAD=false ;;
         tp8ep) TP=8; ENGRAM_OFFLOAD=false; EP_ARGS=(--enable-expert-parallel) ;;
         *) echo "LAYOUT must be dp2, tp8 or tp8ep" >&2; exit 2 ;;
       esac ;;
  *) echo "GPUSET must be a GPU pair, 0-3, 4-7 or 0-7" >&2; exit 2 ;;
esac

DEVICES=(--device /dev/kfd)
for i in "${IDX[@]}"; do
  for node in /sys/bus/pci/devices/0000:${BUSES[$i]}:00.0/drm/card* /sys/bus/pci/devices/0000:${BUSES[$i]}:00.0/drm/renderD*; do
    DEVICES+=(--device "/dev/dri/$(basename "$node")")
  done
done

if [ "${DRY_RUN:-0}" != 1 ]; then
  for i in "${IDX[@]}"; do
    used=$(rocm-smi -d "$i" --showmemuse 2>/dev/null | grep -oP 'VRAM%\): \K[0-9]+' || echo 0)
    if [ "${used:-0}" -gt 1 ]; then
      echo "GPU $i already has ${used}% VRAM in use; refusing to start" >&2; exit 1
    fi
  done
fi

LOG="$LOG_DIR/server_${NAME}_$(date +%Y%m%d-%H%M%S).log"
echo "container $NAME on GPUs $GPUSET (TP$TP ${EP_ARGS[*]}), port $PORT, log $LOG"

MOUNTS=(-v "$MODEL_DIR:/models/DeepSeek-V4.1-Flash:ro")
if [ -n "${TRACE_DIR:-}" ]; then mkdir -p "$TRACE_DIR"; MOUNTS+=(-v "$TRACE_DIR:/traces"); fi
read -r -a EXTRA <<<"${EXTRA_ARGS:-}"
ENVS=(); for kv in ${EXTRA_ENV:-}; do ENVS+=(-e "$kv"); done
TRITON_CACHE=${TRITON_CACHE:-/mnt/llm_data/krai/kasun/triton_cache}
if [ "$TRITON_CACHE" != off ]; then mkdir -p "$TRITON_CACHE"; MOUNTS+=(-v "$TRITON_CACHE:/root/.triton/cache"); fi
for m in ${EXTRA_MOUNTS:-}; do MOUNTS+=(-v "$m"); done
REPLAY_ARGS=(--no-swa-bounded-replay); if [ "${REPLAY:-off}" = on ]; then REPLAY_ARGS=(); fi
NUMA_ARGS=()
if [ "${NUMA:-0}" = 1 ]; then
  node=$(cat "/sys/bus/pci/devices/0000:${BUSES[${IDX[0]}]}:00.0/numa_node")
  NUMA_ARGS=(--cpuset-cpus "$(cat "/sys/bus/pci/devices/0000:${BUSES[${IDX[0]}]}:00.0/local_cpulist")" --cpuset-mems "$node")
fi

CMD=(docker run -d --init --name "$NAME" "${NUMA_ARGS[@]}" \
  "${DEVICES[@]}" --group-add video --ipc=host --security-opt seccomp=unconfined --cap-add SYS_PTRACE \
  -p "$PORT:8000" \
  "${MOUNTS[@]}" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_ROCM_USE_AITER_MOE=1 \
  -e AITER_TRITON_LOG_LEVEL=ERROR \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH="${BREAKABLE:-0}" \
  -e OMP_NUM_THREADS=1 \
  -e VLLM_USE_RUST_FRONTEND="${RUST_FRONTEND:-1}" \
  "${ENVS[@]}" \
  -e PYTHONUNBUFFERED=1 \
  "$IMAGE" /models/DeepSeek-V4.1-Flash \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size "$TP" \
  "${EP_ARGS[@]}" \
  --engram-config "{\"cpu_offload\":$ENGRAM_OFFLOAD}" \
  --language-model-only \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --moe-backend aiter \
  --gpu-memory-utilization "${GPU_MEM:-0.9}" \
  --speculative-config "$SPEC_CONFIG" \
  --max-model-len "${MAX_MODEL_LEN:-1048576}" \
  --max-num-seqs "${MAX_NUM_SEQS:-128}" \
  --max-cudagraph-capture-size 1024 \
  --max-num-batched-tokens 8192 \
  "${REPLAY_ARGS[@]}" \
  --compilation-config "{\"cudagraph_mode\":\"${GRAPH_MODE:-FULL_DECODE_ONLY}\"}" \
  --disable-uvicorn-access-log \
  "${EXTRA[@]}")

if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
"${CMD[@]}"

docker logs -f "$NAME" > "$LOG" 2>&1 &

echo "waiting for http://localhost:$PORT/health ..."
until curl -sf "http://localhost:$PORT/health" >/dev/null; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" != true ]; then
    echo "server exited; see $LOG" >&2; tail -30 "$LOG" >&2; exit 1
  fi
  sleep 15
done
echo "ready: http://localhost:$PORT  (model name deepseek-ai/DeepSeek-V4.1-Flash)"
