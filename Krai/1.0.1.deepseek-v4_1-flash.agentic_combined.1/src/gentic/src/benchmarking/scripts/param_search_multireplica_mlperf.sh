#!/bin/bash
set -eo pipefail
umask 002
REPO_ROOT="${GENTIC_REPO_ROOT:-$HOME/gentic}"  # exported by `benchmarking mlperf`
# One MLPerf (or AgentX) run of benchmarking/prepare_runs.py: its servers, client and, with profile=true, traces. What
# depends on the platform, cluster or engine comes from files prepare_runs writes into the run's folder
# ($BENCH_RESULTS), each from its one definition in src/common: gpu_args.txt (the GPU flags), cluster_mounts.txt,
# serve_cmd.txt / profile_start.json (another engine), overlay_mounts.txt (a kernel patch), client_cmd.txt /
# client_env.txt (AgentX), profile_window.env (the trace window), and for a profiled run on any platform trace_cmd.txt,
# trace_env.txt, trace_mounts.txt and trace_serve_args.txt (common/docker.py traced_server: nsys or rocprofv3).

# Arguments supplied by prepare_runs.py. todo: improve arg passing for maintainability
ARGS=("$@")

if (( ${#ARGS[@]} < 20 )); then
  echo "Received only ${#ARGS[@]} arguments." >&2
  exit 2
fi

BENCH_SIZE=${ARGS[0]}
SCENARIO=${ARGS[1]}
PLATFORM=${ARGS[2]}
BENCH_MODE=${ARGS[3]}
PATCH_NUM=${ARGS[4]}
# ARGS[5] (the signature) and ARGS[10] (launch.no_flag) are not read here
MODEL=${ARGS[6]}
NUM_REPLICAS=${ARGS[7]}
TOTAL_GPUS=${ARGS[8]}
PROFILE=${ARGS[9]}
VLLM_IMAGE=${ARGS[11]}
CONTAINER_IMG=${ARGS[12]}
DATA_FOLDER=${ARGS[13]}
KERNEL_RESULTS_DIR=${ARGS[14]}
BENCH_RESULTS=${ARGS[15]}
PROFILES_DIR=${ARGS[16]}
DOCKER_BENCH_RESULTS=${ARGS[17]}
DOCKER_PROFILES_DIR=${ARGS[18]}

ENV_COUNT=${ARGS[19]}
if [[ ! $ENV_COUNT =~ ^[0-9]+$ ]]; then
  echo "Environment entry count must be a non-negative integer: $ENV_COUNT" >&2
  exit 2
fi

VLLM_ARGS_START=$((20 + ENV_COUNT))
if (( ${#ARGS[@]} < VLLM_ARGS_START )); then
  echo "Expected $ENV_COUNT environment entries, but the argument list ended early." >&2
  exit 2
fi

VLLM_ENVS=("${ARGS[@]:20:ENV_COUNT}")
VLLM_ARGS=("${ARGS[@]:VLLM_ARGS_START}")

# KERNEL PATCH (`benchmarking mlperf --patch DIR`): prepare_runs lists one read-only docker -v per patched file,
# mounted over the image's installed vLLM
OVERLAY_MOUNTS=()
if [ -f "$BENCH_RESULTS/overlay_mounts.txt" ]; then
  while IFS= read -r spec; do
    [ -n "$spec" ] && OVERLAY_MOUNTS+=("-v" "$spec")
  done < "$BENCH_RESULTS/overlay_mounts.txt"
  echo "Kernel patch ${PATCH_NUM}: ${#OVERLAY_MOUNTS[@]} mount arguments"
fi

# The cluster's shared folders (model weights the HF cache links to), read-only in every server: prepare_runs lists them
CLUSTER_MOUNTS=()
if [ -f "$BENCH_RESULTS/cluster_mounts.txt" ]; then
  while IFS= read -r spec; do
    [ -n "$spec" ] && CLUSTER_MOUNTS+=("-v" "$spec")
  done < "$BENCH_RESULTS/cluster_mounts.txt"
fi

# PROFILING VS NORMAL RUN - EASY TO DEBUG
if [ "$PROFILE" = "true" ]; then
  echo "=========================="
  echo "PROFILING RUN"
else
  echo "=========================="
  echo "Normal RUN"
fi

# SETUP =========================================

BASE_FOLDER="$REPO_ROOT"

BENCH_MOUNTS="\
  -v $BASE_FOLDER:/gentic:ro \
  -v $DATA_FOLDER:/root/mlperf_bench \
  -v $DATA_FOLDER/hf_cache:/root/.cache/huggingface \
  -v $DATA_FOLDER/hf_cache:/dataset_cache"

BASE_PORT=8000
# Every container of this run has a name of its own (a stopped container of the previous run may still be in
# removal, and a new one of the same name would fail) and two labels: its owner and this run
RUN_TAG="$(date +%Y%m%d-%H%M%S)-$$"
OWNER="$(id -u)"
LABELS=("--label" "gentic.mlperf.owner=${OWNER}" "--label" "gentic.mlperf.run=${RUN_TAG}")
MODEL_CONTAINER_PREFIX=gentic-mlperf-server-${RUN_TAG}
BENCH_CONTAINER=gentic-mlperf-bench-${RUN_TAG}
ROUTER_CONTAINER=gentic-mlperf-router-${RUN_TAG}
ROUTER_IMAGE=nginx:1.27-alpine

# Data-parallel attention (--data-parallel-size > 1): vLLM listens on SERVER_PORT_BASE and an nginx router on
# BASE_PORT pins every conversation (client X-Session-ID) to one DP rank via the X-data-parallel-rank header
DP=1
TP=$TOTAL_GPUS
for ((k = 0; k < ${#VLLM_ARGS[@]} - 1; k++)); do
  case ${VLLM_ARGS[k]} in
    --data-parallel-size)   DP=${VLLM_ARGS[k + 1]} ;;
    --tensor-parallel-size) TP=${VLLM_ARGS[k + 1]} ;;
  esac
done

# The serve command: vLLM's, or another engine's from serve_cmd.txt (prepare_runs, common.engines). The DP router
# sends vLLM's X-data-parallel-rank header: another engine balances its DP ranks itself.
SERVE_PREFIX=("vllm" "serve" "$MODEL")
ROUTED=0
if [ -f "$BENCH_RESULTS/serve_cmd.txt" ]; then
  mapfile -t SERVE_PREFIX < "$BENCH_RESULTS/serve_cmd.txt"
  echo "Serve command: ${SERVE_PREFIX[*]}"
elif [ "$SCENARIO" = "endpoints" ]; then
  ROUTED=1
fi

SERVER_PORT_BASE=$BASE_PORT
if (( ROUTED )); then
  SERVER_PORT_BASE=9000
  if (( NUM_REPLICAS > 1 )); then
    echo "Router supports one server per node (got ${NUM_REPLICAS} servers with DP=${DP})" >&2
    exit 2
  fi
  # $GENTIC_ROUTER_TEMPLATE picks another template (e.g. another router's); checked before any server starts
  ROUTER_TEMPLATE="${GENTIC_ROUTER_TEMPLATE:-$REPO_ROOT/src/benchmarking/configs/nginx_dp_router.conf}"
  if [ ! -r "$ROUTER_TEMPLATE" ] || ! grep -q @SERVER_PORT@ "$ROUTER_TEMPLATE"; then
    echo "Router template error: ${ROUTER_TEMPLATE} is missing, unreadable or without @SERVER_PORT@" >&2
    exit 2
  fi
fi

if [ "$SCENARIO" = "endpoints" ]; then
  SWEBENCH_CONTAINER=gentic-mlperf-swebench-${RUN_TAG}
  # SWE-bench task images: one tar per image on shared storage, plus this run's image list
  SWEBENCH_IMAGE_CACHE="$DATA_FOLDER/docker_cache/swebench"
  SWEBENCH_IMAGES="$BENCH_RESULTS/swebench_images.txt"
  SWEBENCH_IMAGES_PID=""
fi

BENCH_YAML="${DOCKER_BENCH_RESULTS}/bench_config_resolved.yaml"
echo "Using run-specific container YAML (as container-mount-specific path): $BENCH_YAML"

# PROFILING CONFIG =========================================

DOCKER_PROFILER_DIR="/profiles"  # a replica's profile folder ($PROFILES_DIR/replica-N): the tool writes its trace here
TRACE_WRAP=""
TRACE_MOUNT=()
TRACE_ENV=()
# The trace covers the benchmark only, not model load, compilation and CUDA graph capture: the tool records between
# the profiler start / stop that vLLM calls on /start_profile and /stop_profile (enabled by --profiler-config).
PROFILE_WINDOW=0
PROFILER_ARGS=()
if [ "$PROFILE" = "true" ]; then
  # The traced server, as prepare_runs wrote it from common/docker.py traced_server (the one definition, also of
  # `benchmarking quick --profile`): the tool's command (nsys from the cluster's install, mounted at /opt/nsys;
  # rocprofv3 from the image), its environment, docker -v specs and serve flags. exec: the tool is PID 1 and gets
  # docker stop's SIGTERM, so every process writes its trace.
  if [ ! -f "$BENCH_RESULTS/trace_cmd.txt" ]; then
    echo "ERROR: profile=true without trace_cmd.txt in $BENCH_RESULTS (written by prepare_runs)" >&2
    exit 1
  fi
  mapfile -t TRACE_CMD < "$BENCH_RESULTS/trace_cmd.txt"
  printf -v TRACE_WRAP '%q ' "${TRACE_CMD[@]}"
  TRACE_WRAP="exec ${TRACE_WRAP}"
  while IFS= read -r kv; do [ -n "$kv" ] && TRACE_ENV+=("-e" "$kv"); done < "$BENCH_RESULTS/trace_env.txt"
  while IFS= read -r spec; do
    [ -n "$spec" ] || continue
    host="${spec%%:*}"
    if [[ "$host" == *"*"* ]]; then  # the cluster's glob (no install where the run was prepared): the newest here
      host=$(compgen -G "$host" | sort | tail -n 1 || true)  # no match: empty, the check below says so
      spec="${host}:${spec#*:}"
    fi
    if [ -z "$host" ] || [ ! -e "$host" ]; then
      echo "ERROR: trace mount ${spec%%:*} is not on $(hostname): set GENTIC_<TOOL>_DIR, or tools.<tool> in clusters.yaml" >&2
      exit 1
    fi
    TRACE_MOUNT+=("-v" "$spec")
  done < "$BENCH_RESULTS/trace_mounts.txt"
  mapfile -t PROFILER_ARGS < "$BENCH_RESULTS/trace_serve_args.txt"
  PROFILE_WINDOW=1
fi

# UTILS =========================================

# POST /start_profile or /stop_profile to every replica (directly, not through the DP router); another engine's
# start body (which profiler to start) is in profile_start.json
function profile_window() {
  local action=$1 i port code wait=300 body=()
  # nsys writes the report inside /stop_profile: for 8 GPUs of a large model that takes well over 5 minutes
  [ "$action" = "stop_profile" ] && wait=3600
  if [ "$action" = "start_profile" ] && [ -f "$BENCH_RESULTS/profile_start.json" ]; then
    body=("-H" "Content-Type: application/json" "--data" "@$BENCH_RESULTS/profile_start.json")
  fi
  for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    port=$((SERVER_PORT_BASE + i))
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time "$wait" -X POST "${body[@]}" "http://localhost:${port}/${action}" || true)
    if [ "$code" != "200" ]; then
      echo "${action} failed on replica ${i} (port ${port}, HTTP ${code:-none}): is --profiler-config set?" >&2
      return 1
    fi
  done
  echo "${action^^} $(date --iso-8601=ns)" >> "$BENCH_RESULTS/timeline.txt"
  echo "Profiler: ${action} on ${NUM_REPLICAS} replica(s)."
}

source "$REPO_ROOT/src/benchmarking/scripts/docker_lib.sh"  # remove_container, remove_labeled

function cleanup() {
  if (( ROUTED )); then
    # Per-rank counters (prefix-cache hits/queries, running) for checking routing; no file if the server is down
    curl -sf --max-time 10 "http://localhost:${SERVER_PORT_BASE}/metrics" -o "$BENCH_RESULTS/vllm_metrics_final.prom" || true
  fi
  remove_labeled "gentic.mlperf.run=${RUN_TAG}"  # this run's servers, router, client, SWE-bench service

  if [ "$SCENARIO" = "endpoints" ]; then
    docker ps -aq --filter label=com.mlcommons.endpoints.swebench-run | xargs -r docker rm -f >/dev/null 2>&1 || true
    if [ -n "$SWEBENCH_IMAGES_PID" ]; then
      pkill -P "$SWEBENCH_IMAGES_PID" >/dev/null 2>&1 || true
      kill "$SWEBENCH_IMAGES_PID" >/dev/null 2>&1 || true
    fi
  fi
}
trap cleanup EXIT
cleanup
# Leftovers of this user's earlier runs on this node (a killed run: its servers hold the GPUs and ports), and of runs
# from before the names were per run (fixed names)
remove_labeled "gentic.mlperf.owner=${OWNER}"
for name in gentic-mlperf-router gentic-mlperf-bench gentic-mlperf-swebench $(seq -f "gentic-mlperf-server-%g" 0 7); do
  remove_container "$name"
done

# RUN MODEL =========================================

"$REPO_ROOT/src/benchmarking/scripts/docker_pull_w_cache.sh" "$VLLM_IMAGE"
"$REPO_ROOT/src/benchmarking/scripts/docker_pull_w_cache.sh" "$CONTAINER_IMG"
if (( ROUTED )); then
  "$REPO_ROOT/src/benchmarking/scripts/docker_pull_w_cache.sh" "$ROUTER_IMAGE"
fi

for i in $(seq 0 $((NUM_REPLICAS - 1))); do
  PORT=$((SERVER_PORT_BASE + i))
  GPU_START=$((i * TOTAL_GPUS))
  GPUS="${GPU_START}"
  if [ "$TOTAL_GPUS" -gt 1 ]; then
    for j in $(seq 1 $((TOTAL_GPUS - 1))); do
      GPUS+=",$((GPU_START + j))"
    done
  fi
  echo "Starting replica ${i} on port ${PORT} with GPUs ${GPUS}..."

  if [ "$PROFILE" = "true" ]; then
    LOG_FILE="$BENCH_RESULTS/model_server_profile_tp${TP}_dp${DP}_nr${NUM_REPLICAS}_${i}.log"
  else
    LOG_FILE="$BENCH_RESULTS/model_server_tp${TP}_dp${DP}_nr${NUM_REPLICAS}_${i}.log"
  fi

  DOCKER_CMD=(
    "docker" "run" "-d" "--rm"
    "--name" "${MODEL_CONTAINER_PREFIX}-${i}" "${LABELS[@]}"
    "--entrypoint" "bash"
    "--ipc=host"
    "--network=host"
    "-v" "${DATA_FOLDER}/root_cache/replica-${i}:/root/.cache"
    "-v" "${DATA_FOLDER}/hf_cache:/root/.cache/huggingface"
  )
  # The platform's GPU flags (common/platforms.py docker_gpu_args, written by prepare_runs), for this replica's GPUs
  while IFS= read -r arg; do
    DOCKER_CMD+=("${arg//\{GPUS\}/$GPUS}")
  done < "$BENCH_RESULTS/gpu_args.txt"

  for ENV_SPEC in "${VLLM_ENVS[@]}"; do
    DOCKER_CMD+=("-e" "$ENV_SPEC")
  done

  if [ "$PROFILE" = "true" ]; then
    DOCKER_CMD+=("-v" "${PROFILES_DIR}/replica-${i}:${DOCKER_PROFILER_DIR}" "${TRACE_MOUNT[@]}" "${TRACE_ENV[@]}")
  fi

  DOCKER_CMD+=("${CLUSTER_MOUNTS[@]}" "${OVERLAY_MOUNTS[@]}")

  DOCKER_CMD+=("${VLLM_IMAGE}")

  SERVE_CMD=(
    "${SERVE_PREFIX[@]}"
    "--host" "0.0.0.0"
    "--port" "$PORT"
    "${VLLM_ARGS[@]}"
    "${PROFILER_ARGS[@]}"
  )
  printf -v SERVE_CMD_STRING '%q ' "${SERVE_CMD[@]}"
  DOCKER_CMD+=("-c" "umask 002 && ${TRACE_WRAP}${SERVE_CMD_STRING}")

  echo "=== Running Docker Command ==="
  printf '%s ' "${DOCKER_CMD[@]}"
  echo
  echo "=============================="

  "${DOCKER_CMD[@]}"

  docker logs -f ${MODEL_CONTAINER_PREFIX}-${i} 2>&1 |
    tee "$KERNEL_RESULTS_DIR/logs/current_model_server_tp${TP}_dp${DP}_nr${NUM_REPLICAS}_${i}.log" \
        "$LOG_FILE" \
        >/dev/null 2>&1 &
  echo "Replica ${i} starting on port ${PORT}, logs: $LOG_FILE"
done

# PREPARE SWE-BENCH IMAGES (in the background, while vLLM loads) =====
if [ "$BENCH_MODE" = "acc" ] || [ "$BENCH_MODE" = "both" ]; then
  echo "Preparing SWE-bench images in the background, log: $BENCH_RESULTS/swebench_images.log"
  (
    set -eo pipefail
    # 1. Image list from the client's own code: the run's bench yaml, the client's SWE-bench loader and
    #    option defaults, the scorer's first-N rule, and mini-swe-agent's image naming. The default
    #    workdir keeps the client's dataset cache inside this throwaway container, so the dataset is
    #    fetched from Hugging Face fresh, exactly like the benchmark container does.
    docker run --rm --network host \
      ${BENCH_MOUNTS} \
      --entrypoint bash \
      "$CONTAINER_IMG" \
      -c "umask 002 && python /gentic/src/benchmarking/scripts/build_swebench_image_manifest.py $BENCH_YAML $DOCKER_BENCH_RESULTS/swebench_images.txt"
    # 2. Make every image local: already present -> skip, tar on Lustre -> load, neither -> pull (with the
    #    submitter's docker login) and save. 4 at a time.
    xargs -a "$SWEBENCH_IMAGES" -P 4 -I{} "$REPO_ROOT/src/benchmarking/scripts/docker_pull_w_cache.sh" {} "$SWEBENCH_IMAGE_CACHE"
  ) > "$BENCH_RESULTS/swebench_images.log" 2>&1 &
  SWEBENCH_IMAGES_PID=$!
fi

# WAIT FOR HEALTHY SERVERS =====================================

echo "Waiting for all ${NUM_REPLICAS} replicas to become healthy..."
DEADLINE=$((SECONDS + 2700))

for i in $(seq 0 $((NUM_REPLICAS - 1))); do
  PORT=$((SERVER_PORT_BASE + i))
  until curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; do
    if [ $SECONDS -ge $DEADLINE ]; then
      echo "Timed out waiting for replica ${i} (port ${PORT})."
      docker logs ${MODEL_CONTAINER_PREFIX}-${i} --tail 200
      exit 1
    fi
    if ! docker inspect -f '{{.State.Running}}' ${MODEL_CONTAINER_PREFIX}-${i} 2>/dev/null | grep -q true; then
      # The server exited (a flag its build cannot serve, out of memory): fail now, not at the deadline
      echo "Replica ${i} (port ${PORT}) exited before it was healthy: see its model_server log. Error: server exited during start-up"
      exit 1
    fi
    sleep 20
    echo "  replica ${i} (port ${PORT}) still waiting..."
  done
  echo "Replica ${i} healthy."
done

echo "Servers are running."

# START DP ROUTER =========================================

if (( ROUTED )); then
  ROUTER_CONF="$BENCH_RESULTS/nginx_dp_router.conf"

  SPLIT=""
  for ((r = 0; r < DP - 1; r++)); do
    SPLIT+="    $(awk -v d="$DP" 'BEGIN { printf "%.2f", 100 / d }')% ${r};"$'\n'
  done
  SPLIT+="    * $((DP - 1));"
  CONF=$(<"$ROUTER_TEMPLATE")
  CONF="${CONF//@DP_SPLIT@/$SPLIT}"
  CONF="${CONF//@SERVER_PORT@/$SERVER_PORT_BASE}"
  CONF="${CONF//@ROUTER_PORT@/$BASE_PORT}"
  printf '%s\n' "$CONF" > "$ROUTER_CONF"

  docker run -d --rm --name ${ROUTER_CONTAINER} "${LABELS[@]}" --network host \
    -v "$ROUTER_CONF:/etc/nginx/nginx.conf:ro" \
    -v "$BENCH_RESULTS:/logs" \
    "$ROUTER_IMAGE"
  
  ROUTER_DEADLINE=$((SECONDS + 120))
  until curl -sf "http://localhost:${BASE_PORT}/health" >/dev/null 2>&1; do
    if ! docker inspect ${ROUTER_CONTAINER} >/dev/null 2>&1; then
      echo "DP router exited during startup, see $BENCH_RESULTS/nginx_dp_router_error.log" >&2
      exit 1
    fi
    if (( SECONDS >= ROUTER_DEADLINE )); then
      echo "Router not healthy after 120 s (upstream 502?), see $BENCH_RESULTS/nginx_dp_router_error.log" >&2
      exit 1
    fi
    sleep 2
  done

  echo "Router healthy: ${DP} rank(s) behind port ${BASE_PORT}."
fi

# gentic's own provenance, kept out of provenance.txt (which submission packages copy as it is): the Slurm job, the
# gentic commit and whether the checkout had uncommitted changes, the Claude Code session, the router template
{ echo "slurm: job ${SLURM_JOB_ID:-none} node ${SLURMD_NODENAME:-none}"
  CHANGES=$(git --no-optional-locks -C "$REPO_ROOT" status --porcelain --untracked-files=no 2>/dev/null)  # no pipe
  echo "gentic: $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)${CHANGES:+ (uncommitted changes)}"
  echo "claude session: ${CLAUDE_CODE_SESSION_ID:-none}"
  if (( ROUTED )); then echo "router template: $ROUTER_TEMPLATE"; fi
} > "$BENCH_RESULTS/gentic_provenance.txt" 2>&1 || true

{ echo "host: $(hostname)  $(date --iso-8601=seconds)"
  # {{json}}, not {{join}}: docker 27's join rejects .RepoDigests ([]interface {}), which left these lines empty
  for img in "$VLLM_IMAGE" "$CONTAINER_IMG" "$ROUTER_IMAGE"; do
    echo "image: $img $(docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$img" 2>/dev/null)"; done
  case "$PLATFORM" in
    (nvidia) nvidia-smi --query-gpu=index,name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv || echo "nvidia-smi unavailable" ;;
    (amd) rocm-smi --showproductname --showdriverversion --showmaxpower --showmeminfo vram --showclocks || echo "rocm-smi unavailable" ;;
  esac
  (cd "$REPO_ROOT/src/benchmarking/tokenizers/deepseek-v4.1-flash" && sha256sum -c SHA256SUMS) || echo "TOKENIZER CHECK FAILED"
  ls "$DATA_FOLDER/hf_cache/hub/datasets--princeton-nlp--SWE-bench_Verified/snapshots/" 2>/dev/null || echo "SWE-bench Verified not cached yet (the client downloads it)"
} > "$BENCH_RESULTS/provenance.txt" 2>&1 || true

# Wait for the images before anything else: loads must not overlap the measured perf phase.
if [ -n "$SWEBENCH_IMAGES_PID" ]; then
  echo "Waiting for SWE-bench images..."
  if ! wait "$SWEBENCH_IMAGES_PID"; then
    echo "SWE-bench image preparation failed, see $BENCH_RESULTS/swebench_images.log" >&2
    exit 1
  fi
  SWEBENCH_IMAGES_PID=""
  echo "SWE-bench images ready: $(wc -l < "$SWEBENCH_IMAGES") images."
fi

for i in $(seq 20); do curl -s -o /dev/null -w '%{time_total}\n' "http://localhost:${BASE_PORT}/health" || echo "fail"; done > "$BENCH_RESULTS/net_baseline_s.txt"
echo "SERVER_READY $(date --iso-8601=ns)" >> "$BENCH_RESULTS/timeline.txt"

# RUN BENCHMARK =========================================

echo "All replicas healthy. Starting benchmark."

if [ "$SCENARIO" = "endpoints" ]; then
  mkdir -p "$BENCH_RESULTS/swebench"
  docker run -d --rm \
    --name ${SWEBENCH_CONTAINER} "${LABELS[@]}" \
    --network host \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v "$BENCH_RESULTS/swebench:/artifacts" \
    --entrypoint bash \
    ${CONTAINER_IMG} \
    -c "umask 002 && cd /artifacts && export PATH=/opt/endpoints/src/inference_endpoint/evaluation/swebench_service/.venv/bin:\$PATH && python -m swebench_service --host 127.0.0.1 --port 18080 --artifact-root /artifacts --allow-unauthenticated"
  docker logs -f ${SWEBENCH_CONTAINER} > "$BENCH_RESULTS/swebench_service.log" 2>&1 &
  until curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1; do
    if ! docker inspect ${SWEBENCH_CONTAINER} >/dev/null 2>&1; then
      echo "SWE-bench service exited during startup, see $BENCH_RESULTS/swebench_service.log" >&2
      exit 1
    fi
    sleep 5
  done
  echo "SWE-bench service healthy."
fi

# The client: the MLPerf Endpoints client in its container, or another benchmark's client on the host (client_cmd.txt,
# one argument per line, with the variables of client_env.txt: AgentX, benchmarking/agentx.py)
CLIENT_CMD=()
if [ -f "$BENCH_RESULTS/client_cmd.txt" ]; then
  mapfile -t CLIENT_CMD < "$BENCH_RESULTS/client_cmd.txt"
  mapfile -t CLIENT_ENV < "$BENCH_RESULTS/client_env.txt"
fi
BENCH_COMMAND="umask 002 && inference-endpoint benchmark from-config -c $BENCH_YAML"
if [ "$SCENARIO" = "endpoints" ]; then
  BENCH_COMMAND+=" --mode $BENCH_MODE"
fi

# The trace covers the whole benchmark, or with profile_window.env (launch.profile_window) PROFILE_DURATION_S seconds
# from PROFILE_START_S after its start, on a timer next to the client; with PROFILE_AFTER (AgentX) after that line in
# the client's log instead (its measured phase starts after a warmup of minutes)
PROFILE_TIMER=""
if (( PROFILE_WINDOW )); then
  if [ -f "$BENCH_RESULTS/profile_window.env" ]; then
    PROFILE_AFTER=""
    source "$BENCH_RESULTS/profile_window.env"
    echo "Profiler: window of ${PROFILE_DURATION_S} s, ${PROFILE_START_S} s into the benchmark${PROFILE_AFTER:+ (from \"$PROFILE_AFTER\")}"
    ( if [ -n "$PROFILE_AFTER" ]; then
        until grep -qF -- "$PROFILE_AFTER" "$BENCH_RESULTS/client.log" 2>/dev/null; do sleep 5; done
      fi
      sleep "$PROFILE_START_S" && profile_window start_profile && touch "$BENCH_RESULTS/.profile_started" \
        && sleep "$PROFILE_DURATION_S" && profile_window stop_profile ) &
    PROFILE_TIMER=$!
  else
    profile_window start_profile || exit 1
  fi
fi

echo "BENCH_START $(date --iso-8601=ns)" >> "$BENCH_RESULTS/timeline.txt"

# The client's HTTP workers must start within 60 s: on a node busy with the servers' own start-up they can miss it
# ("Workers failed to initialize"), before any request. Then the client runs once more; the servers stay up.
for CLIENT_TRY in 1 2; do
  BENCH_STATUS=0
  {  # in a list ending with ||, so errexit / pipefail leave the client's exit code to the checks below
    if (( ${#CLIENT_CMD[@]} )); then
      env "${CLIENT_ENV[@]}" "${CLIENT_CMD[@]}" 2>&1 | tee "$BENCH_RESULTS/client.log"
      BENCH_STATUS=${PIPESTATUS[0]}
    else
      docker run --rm \
        --name ${BENCH_CONTAINER} "${LABELS[@]}" \
        --network host \
        --shm-size=128g \
        ${BENCH_MOUNTS} \
        -e HF_TOKEN="${HF_TOKEN}" \
        --entrypoint bash \
        ${CONTAINER_IMG} \
        -c "$BENCH_COMMAND" 2>&1 | tee "$BENCH_RESULTS/client.log"
      BENCH_STATUS=${PIPESTATUS[0]}
    fi
  } || true
  if (( BENCH_STATUS != 0 && CLIENT_TRY == 1 )) && grep -q "Workers failed to initialize" "$BENCH_RESULTS/client.log"; then
    echo "WARNING: the client's workers did not start in time; running the client again" >&2
    echo "BENCH_CLIENT_RETRY $(date --iso-8601=ns)" >> "$BENCH_RESULTS/timeline.txt"
    sleep 30
    continue
  fi
  break
done

echo "FINISHED BENCHMARKING"
echo "BENCH_END $(date --iso-8601=ns)" >> "$BENCH_RESULTS/timeline.txt"

if [ -n "$PROFILE_TIMER" ]; then
  if [ -f "$BENCH_RESULTS/.profile_started" ]; then
    wait "$PROFILE_TIMER" || echo "WARNING: the profile window's stop_profile failed" >&2
  else
    kill "$PROFILE_TIMER" 2>/dev/null || true
    echo "WARNING: the benchmark ended before the profile window started (${PROFILE_START_S} s): no trace" >&2
  fi
  rm -f "$BENCH_RESULTS/.profile_started"
elif (( PROFILE_WINDOW )); then
  profile_window stop_profile || echo "WARNING: stop_profile failed; the trace may run until the server stops" >&2
fi

# The client exits 4 when the bench config's run_timeout_s ends it (short benches cap the time on purpose): its
# partial report is the result when no sample failed. Anything else is a failure.
if (( BENCH_STATUS == 4 )) && grep -q "^WARNING: run was interrupted" "$BENCH_RESULTS/report.txt" 2>/dev/null \
    && grep -qE '^Total samples failed: 0$' "$BENCH_RESULTS/report.txt"; then
  echo "Benchmark stopped at the bench's time cap (run_timeout_s): partial report, no failed samples"
  echo "BENCH_CAPPED $(date --iso-8601=ns)" >> "$BENCH_RESULTS/timeline.txt"
  BENCH_STATUS=0
fi
if (( BENCH_STATUS != 0 )); then
  echo "Benchmark container exited with ${BENCH_STATUS}" >&2
  exit "$BENCH_STATUS"
fi

# The output check: greedy answers to fixed prompts (benchmarking/probe.py, as in the quick benchmark), compared
# between a patched run and its base run. The servers are still up.
python3 "$REPO_ROOT/src/benchmarking/probe.py" "$MODEL" "$BASE_PORT" "$BENCH_RESULTS/probe.json" \
  && echo "PROBE_DONE $(date --iso-8601=ns)" >> "$BENCH_RESULTS/timeline.txt" \
  || echo "WARNING: the output probe failed (no probe.json)" >&2

# (the MLPerf client's report; another client checks its own failures: AgentX stops above 10% failed requests)
if (( ! ${#CLIENT_CMD[@]} )) && ! grep -qE '^Total samples failed: 0$' "$BENCH_RESULTS/report.txt"; then
  echo "Benchmark had failed samples or no report, see $BENCH_RESULTS" >&2
  exit 1
fi

# A profiled run: stop the servers, which writes the traces ===================
TIME_LIMIT_PROFILING=1200  # seconds a server may take to write its trace

if [ "$PROFILE" = "true" ]; then
  echo "Running Profiling"
  mkdir -p "${KERNEL_RESULTS_DIR}/kernels"
  echo "Stopping model containers (waiting for the trace tool to write the traces)..."
  for i in $(seq 0 $((NUM_REPLICAS - 1))); do
    docker stop --time=${TIME_LIMIT_PROFILING} ${MODEL_CONTAINER_PREFIX}-${i}
  done
  echo "Model containers stopped."

  echo "Trace written: report it with \`profiling report -e ${KERNEL_RESULTS_DIR}\`"
fi
