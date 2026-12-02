#!/usr/bin/env bash
# Run one MLPerf Endpoints agentic point for DeepSeek-V4.1-Flash, detached from the
# terminal so a multi-hour point survives the session that started it.
#
#   ./run_point.sh <concurrency> official [mandatory] [trajectories]
#   ./run_point.sh <concurrency> debug                # 64 trajectories, stop-early
#   ./run_point.sh <concurrency> swebench             # SWE-bench only (--mode acc); the
#                                                     # concurrency only names the run
#
#   PORT        server or router port            (default 8000)
#   CONTAINER   vLLM container whose log to keep (default dsv41-$USER-gpu0-3)
#   TRAJ_DEBUG  trajectories for a debug run     (default 64)
#
# official   613 trajectories (or the multiple given), stop_issuing false, --mode perf
# mandatory  adds SWE-bench (--mode both); needs the SWE-bench service on :18080 and
#            SWEBENCH_SERVICE_AUTH_TOKEN exported
#
# Writes runs/C<conc>-<stamp>/ with the client's outputs plus server_configs/:
# provenance.txt, net_baseline_s.txt, the server log for the run, and the
# resolved client config. Check it afterwards with ./check_point.py.
set -euo pipefail

CONC=${1:?concurrency}
KIND=${2:?official or debug}
MANDATORY=${3:-}
PORT=${PORT:-8000}
CONTAINER=${CONTAINER:-dsv41-${USER}-gpu0-3}
HERE=$(cd "$(dirname "$0")" && pwd)
ENDPOINTS=/home/kasun/endpoints
DATASET=/home/kasun/mlperf-datasets/agentic/mlperf_agentic_inference_dataset.jsonl
TOKENIZER=$HERE/tokenizers/deepseek-v4.1-flash
MODEL_DIR=/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash

case "$KIND" in
  official) STOP_EARLY=false; TRAJ=${4:-613}; MODE=perf
            if [ "$MANDATORY" = mandatory ]; then MODE=both; fi ;;
  debug)    STOP_EARLY=true; TRAJ=${TRAJ_DEBUG:-64}; MODE=perf ;;
  swebench) STOP_EARLY=false; TRAJ=613; MODE=acc ;;
  *) echo "second argument must be official, debug or swebench" >&2; exit 2 ;;
esac
if [ "$KIND" = official ] && [ $((TRAJ % 613)) -ne 0 ]; then
  echo "official runs need a multiple of 613 trajectories" >&2; exit 2
fi
if [ "$MODE" != perf ]; then
  if [ -z "${SWEBENCH_SERVICE_AUTH_TOKEN:-}" ] && [ -s "$HERE/.swebench_token" ]; then
    SWEBENCH_SERVICE_AUTH_TOKEN=$(cat "$HERE/.swebench_token")
  fi
  if [ -z "${SWEBENCH_SERVICE_AUTH_TOKEN:-}" ] || ! curl -sf http://127.0.0.1:18080/health >/dev/null; then
    echo "SWE-bench needs the service (./start_swebench_service.sh) and its token" >&2; exit 2
  fi
fi
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "no server on :$PORT" >&2; exit 1; }

STAMP=$(date -u +%Y%m%d-%H%M%S)
SUFFIX=""
if [ "$KIND" = debug ]; then SUFFIX=-debug; fi
if [ "$KIND" = swebench ]; then SUFFIX=-swebench; fi
TAG="C${CONC}${SUFFIX}-${STAMP}"
RUN=$HERE/runs/$TAG
SC=$RUN/server_configs
mkdir -p "$SC"

sed -e "s|__CONC__|$CONC|" -e "s|__STOP_EARLY__|$STOP_EARLY|" -e "s|__TRAJ__|$TRAJ|" -e "s|__PORT__|$PORT|" \
    -e "s|__REPORT_DIR__|$RUN|" -e "s|__SWEBENCH_TOKEN__|${SWEBENCH_SERVICE_AUTH_TOKEN:-unset}|" \
    "$HERE/bench_template.yaml" > "$SC/bench_config_resolved.yaml"

# Everything below runs detached; this shell returns as soon as it is launched.
setsid nohup bash -s -- "$RUN" "$SC" "$PORT" "$CONTAINER" "$MODE" "$ENDPOINTS" "$DATASET" "$TOKENIZER" "$MODEL_DIR" \
  > "$RUN/run_point.log" 2>&1 <<'DETACHED' &
set -uo pipefail
RUN=$1 SC=$2 PORT=$3 CONTAINER=$4 MODE=$5 ENDPOINTS=$6 DATASET=$7 TOKENIZER=$8 MODEL_DIR=$9

# The 8-GPU layout runs as replica containers CONTAINER-r0, CONTAINER-r1 behind a router.
if docker inspect "$CONTAINER" >/dev/null 2>&1; then
  REPLICAS=("$CONTAINER")
else
  mapfile -t REPLICAS < <(docker ps --format '{{.Names}}' --filter "name=^${CONTAINER}-r[0-9]+$" | sort)
fi

{
  echo "host: $(hostname)   started (UTC): $(date -u +%FT%TZ)"
  echo "containers: ${REPLICAS[*]}"
  docker inspect "${REPLICAS[0]}" --format 'image: {{.Config.Image}}  image_id: {{.Image}}' 2>/dev/null
  docker exec "${REPLICAS[0]}" python3 -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__, "hip", torch.version.hip)' 2>/dev/null
  args=$(docker inspect "${REPLICAS[0]}" --format '{{join .Args " "}}')
  tp=$(grep -oP -- '--tensor-parallel-size \K[0-9]+' <<<"$args" || echo 1)
  dp=$(( ${#REPLICAS[@]} * $(grep -oP -- '--data-parallel-size \K[0-9]+' <<<"$args" || echo 1) ))
  echo "layout: tp=$tp dp=$dp gpus_used=$((tp * dp)) gpus_installed=$(rocm-smi --showproductname 2>/dev/null | grep -c 'Card SKU')"
  echo "server args: $args"
  echo "--- GPUs (rocm-smi):"
  rocm-smi --showproductname --showpower --showmaxpower --showmemuse 2>/dev/null | grep -E 'GPU\[' | grep -E 'Card SKU|Max Graphics Package Power|Average Graphics Package Power|VRAM%'
  echo "--- driver: $(cat /sys/module/amdgpu/version 2>/dev/null || modinfo -F version amdgpu 2>/dev/null)"
  echo "--- checkpoint revision (hf download metadata): $(head -1 "$MODEL_DIR"/.cache/huggingface/download/config.json.metadata 2>/dev/null)"
  echo "--- dataset sha256: $(sha256sum "$DATASET" | cut -d' ' -f1)"
  echo "--- client tokenizer:"; (cd "$TOKENIZER" && sha256sum -c SHA256SUMS)
  echo "--- client: inference_endpoint $(git -C "$ENDPOINTS" rev-parse HEAD)"
} > "$SC/provenance.txt" 2>&1

for _ in $(seq 20); do
  curl -s -o /dev/null -w '%{time_total}\n' "http://localhost:$PORT/health"
done > "$SC/net_baseline_s.txt"

SINCE=$(date -u +%FT%TZ)
echo "client start (UTC): $SINCE" >> "$SC/provenance.txt"
cd "$ENDPOINTS"
uv run inference-endpoint benchmark from-config --config "$SC/bench_config_resolved.yaml" --mode "$MODE" \
  > "$RUN/client.log" 2>&1
STATUS=$?
echo "client exit $STATUS, finished (UTC): $(date -u +%FT%TZ)" >> "$SC/provenance.txt"
for c in "${REPLICAS[@]}"; do
  docker logs --since "$SINCE" "$c" > "$SC/model_server_$c.log" 2>&1
done
exit $STATUS
DETACHED

echo "launched $TAG (concurrency $CONC, $TRAJ trajectories, mode $MODE), detached"
echo "  progress: tail -c 300 $RUN/client.log | tr '\r' '\n' | tail -1"
echo "  check:    $HERE/check_point.py $RUN${MANDATORY:+ --mandatory}"
