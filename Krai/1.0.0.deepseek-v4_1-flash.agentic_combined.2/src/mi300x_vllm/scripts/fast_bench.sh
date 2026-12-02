#!/usr/bin/env bash
# Fast benchmark cycle (~40 min) for DeepSeek-V4.1-Flash on MI300X — dev/optimization use only.
#   prewarm → start server (or reuse) → preflight → short client run → summary → log row
#
# Usage:
#   scripts/fast_bench.sh <tag> [-c N] [--reuse-server] [--profiler]
#                         [--server-arg ARG]... [--env K=V]... [--mount HOST:CTR[:ro]]...
#                         [--patch ID]... [--no-patches] [--note "text"]
#                         [--replicas N] [--dp-router]
#                         [--mode perf|both] [--trajectories N] [--template FILE]
#
#   <tag>            short experiment id, e.g. baseline-a, engram-off, k1-tile64
#   -c N             target concurrency (default 32)
#   --reuse-server   do not (re)start; use whatever answers on $PORT
#   --profiler       add --profiler-config so /start_profile works (profiling servers only)
#   --server-arg     extra vLLM CLI arg (repeatable; quote args with spaces)
#   --env            extra container env (repeatable)
#   --mount          extra bind mount (repeatable) — for ad-hoc files; tracked kernel
#                    patches should use --patch / patches/MANIFEST instead
#   --patch          candidate patch id under patches/ to overlay on top of the KEPT
#                    stack from patches/MANIFEST (repeatable; see patches/README.md)
#   --no-patches     ignore patches/MANIFEST (bare pinned image, e.g. re-baselining)
#   --note           free text for the experiment-log row
#   --replicas N     N independent vLLM servers (GPUS split evenly, TP = GPUs/N unless TP is set) on PORT+1..PORT+N,
#                    behind an nginx session router on PORT (split_clients on the client's X-Session-ID, so every
#                    conversation stays on one replica = H200 submission recipe for C >= 128, without vLLM internal DP)
#   --dp-router      one vLLM server with --data-parallel-size N (pass via --server-arg) on PORT+1, nginx on PORT pins
#                    each X-Session-ID to a DP rank via the X-data-parallel-rank header (the vLLM-internal-DP variant)
#   --template FILE  FULL (submission-style) run: render FILE (templates/bench_config.yaml.template) with {{C}},
#                    {{TRAJECTORIES}}, {{SWEBENCH_WORKERS}} (= min(C,100)) and the SWE-bench token from the environment,
#                    instead of the fast BASE_CFG; also records 20 GET /health round trips (net_baseline_s.txt)
#   --trajectories N num_trajectories_to_issue for --template (positive multiple of 613; default 613)
#   --mode perf|both client mode (both = + SWE-bench; needs SWEBENCH_SERVICE_AUTH_TOKEN and the service on :18080)
#
# Env overrides: GPUS (default 4,5,6,7), TP (default = number of GPUs), PORT (9000), IMAGE, MODEL_DIR, TOK_DIR, DATASET,
#                RUNS_ROOT, CLIENT_TIMEOUT (1800), SERVER_NAME (vllm-fast), LOG (docs/tp4_experiment_log.md)
#                ROUTER (nginx | haproxy; haproxy = load-aware sticky router for --replicas, scripts/haproxy_router.sh)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
GPUS="${GPUS:-4,5,6,7}"; PORT="${PORT:-9000}"
IMAGE="${IMAGE:-vllm/vllm-openai-rocm:nightly-rocm100-5555a2d8f7116b2b4877f66516f4128176cf722a}"
CLIENT_IMAGE="${CLIENT_IMAGE:-wongcannan/mlperf-endpoints:v1.1}"
MODEL_DIR="${MODEL_DIR:-/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash}"
TOK_DIR="${TOK_DIR:-/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash-tokenizer}"
DATASET="${DATASET:-/mnt/llm_data/krai/datasets/mlperf_agentic_inference_dataset.jsonl}"
RUNS_ROOT="${RUNS_ROOT:-/mnt/llm_data/krai/mlperf/runs}"
CLIENT_TIMEOUT="${CLIENT_TIMEOUT:-1800}"
SERVER_NAME="${SERVER_NAME:-vllm-fast}"
LOG="${LOG:-$REPO/docs/tp4_experiment_log.md}"
BASE_CFG="${BASE_CFG:-$REPO/configs/bench/c32_fast.yaml}"

TAG="${1:-}"; [ -n "$TAG" ] || { sed -n '2,20p' "$0"; exit 1; }; shift
C=32; REUSE=0; PROFILER=0; NO_PATCHES=0; NOTE=""; SERVER_ARGS=(); ENVS=(); MOUNTS=(); CAND_PATCHES=(); REPLICAS=1; DP_ROUTER=0
MODE=perf; TRAJ=613; TEMPLATE=""
ROUTER_IMAGE="${ROUTER_IMAGE:-nginx:1.27-alpine}"; ROUTER="${ROUTER:-nginx}"
while [ $# -gt 0 ]; do
  case "$1" in
    -c) C="$2"; shift 2;;
    --reuse-server) REUSE=1; shift;;
    --profiler) PROFILER=1; shift;;
    --server-arg) SERVER_ARGS+=("$2"); shift 2;;
    --env) ENVS+=(-e "$2"); shift 2;;
    --mount) MOUNTS+=(-v "$2"); shift 2;;
    --patch) CAND_PATCHES+=("$2"); shift 2;;
    --no-patches) NO_PATCHES=1; shift;;
    --note) NOTE="$2"; shift 2;;
    --replicas) REPLICAS="$2"; shift 2;;
    --mode) MODE="$2"; shift 2;;
    --trajectories) TRAJ="$2"; shift 2;;
    --template) TEMPLATE="$2"; shift 2;;
    --dp-router) DP_ROUTER=1; shift;;
    *) echo "unknown arg: $1" >&2; exit 1;;
  esac
done
[[ "$C" =~ ^[0-9]+$ ]] || { echo "ERROR: -c must be a number, got '$C'" >&2; exit 1; }
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
TP="${TP:-$(( NGPU / REPLICAS ))}"   # TP override (e.g. TP=4 with 8 GPUs + --server-arg --data-parallel-size --server-arg 2)
DP=1; for ((k = 0; k < ${#SERVER_ARGS[@]}; k++)); do [ "${SERVER_ARGS[k]}" = "--data-parallel-size" ] && DP="${SERVER_ARGS[k+1]}"; done
ROUTED=0; { [ "$REPLICAS" -gt 1 ] || [ "$DP_ROUTER" = 1 ]; } && ROUTED=1
VLLM_PORT_BASE=$PORT; [ "$ROUTED" = 1 ] && VLLM_PORT_BASE=$((PORT + 1))
RUN_DIR="$RUNS_ROOT/fast_${TAG}_C${C}"
mkdir -p "$RUN_DIR/server_configs"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { echo "[$(date -u +%T)] $*" | tee -a "$RUN_DIR/fast_bench.log"; }
say "fast_bench tag=$TAG C=$C TP=$TP DP=$DP replicas=$REPLICAS router=$ROUTED GPUs=$GPUS run_dir=$RUN_DIR"

# ── tracked kernel patches (patches/MANIFEST + --patch candidates) ──────────
# --no-patches alone: bare image. --no-patches with --patch: only the candidates (MANIFEST skipped),
# e.g. a frozen image that already carries the KEPT stack plus one candidate overlay.
PATCH_IDS="none"
if [ "$NO_PATCHES" = 1 ] && [ "${#CAND_PATCHES[@]}" -gt 0 ]; then
  export SKIP_MANIFEST=1; NO_PATCHES=0
  say "MANIFEST skipped (--no-patches); candidate overlays only: ${CAND_PATCHES[*]}"
fi
if [ "$NO_PATCHES" = 0 ]; then
  PATCH_IDS=$("$REPO/scripts/apply_patches.sh" ids "${CAND_PATCHES[@]:-}" | paste -sd, -) || true
  PATCH_IDS="${PATCH_IDS:-none}"
  if [ "$PATCH_IDS" != none ]; then
    if [ "$REUSE" = 1 ]; then
      say "WARNING: --reuse-server — patch overlays ($PATCH_IDS) are NOT applied to the running server"
    else
      while IFS= read -r m; do [ -n "$m" ] && MOUNTS+=(-v "$m"); done \
        < <("$REPO/scripts/apply_patches.sh" mounts "${CAND_PATCHES[@]:-}" 2> >(tee -a "$RUN_DIR/fast_bench.log" >&2))
      say "patches applied: $PATCH_IDS"
    fi
  fi
fi

# ── bench config ────────────────────────────────────────────────────────────
if [ -n "$TEMPLATE" ]; then
  [ $(( TRAJ % 613 )) = 0 ] && [ "$TRAJ" -gt 0 ] || { say "ERROR: --trajectories must be a positive multiple of 613"; exit 1; }
  if [ "$MODE" = both ] && [ -z "${SWEBENCH_SERVICE_AUTH_TOKEN:-}" ]; then say "ERROR: --mode both needs SWEBENCH_SERVICE_AUTH_TOKEN"; exit 1; fi
  if [ "$MODE" = both ] && [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://localhost:18080/health || true)" != 200 ]; then say "ERROR: SWE-bench service not healthy on :18080"; exit 1; fi
  SWW=$(( C < 100 ? C : 100 ))
  sed -e "s/{{C}}/$C/g" -e "s/{{TRAJECTORIES}}/$TRAJ/g" -e "s/{{SWEBENCH_WORKERS}}/$SWW/g" -e "s|http://localhost:9000|http://localhost:$PORT|" "$TEMPLATE" > "$RUN_DIR/server_configs/bench_config_resolved.yaml"
  # RB-13: the token stays a ${SWEBENCH_SERVICE_AUTH_TOKEN:-} placeholder in the rendered file; the client container gets it
  # via -e and resolves it itself (inference_endpoint.config.utils.resolve_env_vars). Refuse to continue if a secret leaked in.
  if [ -n "${SWEBENCH_SERVICE_AUTH_TOKEN:-}" ] && grep -qF -- "$SWEBENCH_SERVICE_AUTH_TOKEN" "$RUN_DIR/server_configs/bench_config_resolved.yaml"; then
    say "ERROR: the SWE-bench token was written into bench_config_resolved.yaml; refusing to run"; exit 1; fi
  say "FULL run: template=$(basename "$TEMPLATE") mode=$MODE trajectories=$TRAJ swebench_workers=$SWW"
else
  sed -e "s/target_concurrency: .*/target_concurrency: $C/" -e "s/fast-C32/fast-C$C/" -e "s|http://localhost:9000|http://localhost:$PORT|" "$BASE_CFG" > "$RUN_DIR/server_configs/bench_config_resolved.yaml"
fi

# ── server ──────────────────────────────────────────────────────────────────
SERVER_T0=$(ts)
if [ "$REUSE" = 1 ]; then
  say "reusing server on :$PORT"
  docker ps --format '{{.Names}} {{.Image}}' | tee -a "$RUN_DIR/fast_bench.log" >/dev/null
else
  for ctr in $(docker ps -a --format '{{.Names}}' | grep -E "^${SERVER_NAME}(-[0-9]+|-router)?$"); do
    say "removing previous $ctr (running or exited)"; docker rm -f "$ctr" >/dev/null
  done
  if ss -ltn "( sport = :$PORT )" | grep -q LISTEN; then
    say "ERROR: port $PORT already in use by another server; pass --reuse-server or set PORT"; exit 1
  fi
  bash "$REPO/scripts/prewarm_weights.sh" "$MODEL_DIR" | tee -a "$RUN_DIR/fast_bench.log"
  PROF=(); if [ "$PROFILER" = 1 ]; then
    mkdir -p "$RUN_DIR/torch_traces"; MOUNTS+=(-v "$RUN_DIR/torch_traces:/profile_out/torch_traces")
    PROF=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/profile_out/torch_traces","torch_profiler_record_shapes":true}')
  fi
  # Persistent Triton/Gluon kernel cache: skips the ~55 s JIT warmup recompile on every start. Keys hash the
  # kernel source, so overlay patches never hit stale binaries. TRITON_CACHE_HOST=off for a cold-start measurement.
  TRITON_CACHE_HOST=${TRITON_CACHE_HOST:-/mnt/llm_data/krai/triton_cache}
  if [ "$TRITON_CACHE_HOST" != off ]; then
    mkdir -p "$TRITON_CACHE_HOST"; MOUNTS+=(-v "$TRITON_CACHE_HOST:/root/.triton/cache")
  fi
  IFS=, read -r -a GPU_LIST <<< "$GPUS"; PER=$(( NGPU / REPLICAS ))
  for ((i = 0; i < REPLICAS; i++)); do
    if [ "$REPLICAS" -gt 1 ]; then
      NAME="$SERVER_NAME-$i"; RGPUS=$(IFS=,; echo "${GPU_LIST[*]:$((i*PER)):$PER}"); RPORT=$((VLLM_PORT_BASE + i))
      LOGF="$RUN_DIR/server_configs/model_server_tp${TP}_dp${DP}_nr${REPLICAS}_${i}.log"
    else
      NAME="$SERVER_NAME"; RGPUS="$GPUS"; RPORT=$VLLM_PORT_BASE; LOGF="$RUN_DIR/server_configs/model_server.log"
    fi
    CMD=(docker run -d --name "$NAME" --ulimit nofile=1048576:1048576 --ipc host --privileged --device /dev/kfd --device /dev/dri
      --security-opt seccomp=unconfined --network host
      -v "$MODEL_DIR:/models/DeepSeek-V4.1-Flash:ro"
      -e ROCR_VISIBLE_DEVICES="$RGPUS" -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MOE=1
      -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 -e VLLM_ENGINE_READY_TIMEOUT_S=2700
      -e SAFETENSORS_FAST_GPU=1 -e HIP_FORCE_DEV_KERNARG=1 -e OMP_NUM_THREADS=1
      "${ENVS[@]}" "${MOUNTS[@]}"
      "$IMAGE" /models/DeepSeek-V4.1-Flash
      --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --host 0.0.0.0 --port "$RPORT"
      --tensor-parallel-size "$TP" --gpu-memory-utilization 0.9 --moe-backend aiter
      --max-num-seqs 1024 --max-num-batched-tokens 8192 --max-cudagraph-capture-size 1024
      --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
      --engram-config '{"cpu_offload":true}'
      --enable-prefix-caching --language-model-only
      --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
      --enable-auto-tool-choice
      --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false,"disable_eagle_block_drop":true}'
      "${PROF[@]}" "${SERVER_ARGS[@]}")
    # Merge per-point overrides into the base command (rule book RB-1): each vLLM flag and each -e variable appears once,
    # at its first position, with its LAST value, which is what vLLM's argparse / docker would apply anyway.
    mapfile -d '' CMD < <(printf '%s\0' "${CMD[@]}" | python3 -c '
import sys
a = sys.stdin.buffer.read().split(b"\0")[:-1]; img = sys.argv[1].encode(); i = a.index(img)
def merge(seq, is_flag):
    out, pos = [], {}
    k = 0
    while k < len(seq):
        t = seq[k]
        if is_flag(t):
            val = [seq[k + 1]] if k + 1 < len(seq) and not seq[k + 1].startswith(b"--") and t != b"-e" else []
            key = (t, seq[k + 1].split(b"=", 1)[0]) if t == b"-e" else (t,)
            item = [t, seq[k + 1]] if t == b"-e" else [t] + val
            if key in pos: out[pos[key]] = item
            else: pos[key] = len(out); out.append(item)
            k += len(item)
        else: out.append([t]); k += 1
    return [x for it in out for x in it]
docker = merge(a[:i], lambda t: t == b"-e")
vllm = a[i + 1:i + 2] + merge(a[i + 2:], lambda t: t.startswith(b"--"))
sys.stdout.buffer.write(b"\0".join(docker + [img] + vllm) + b"\0")' "$IMAGE")
    printf '%q ' "${CMD[@]}" >> "$RUN_DIR/server_configs/server_cmd.txt"; echo >> "$RUN_DIR/server_configs/server_cmd.txt"
    say "starting $NAME (GPUs $RGPUS, port $RPORT)"; "${CMD[@]}" >/dev/null
    ( docker logs -f "$NAME" > "$LOGF" 2>&1 & )
  done
  t0=$(date +%s)
  for ((i = 0; i < REPLICAS; i++)); do
    NAME="$SERVER_NAME"; [ "$REPLICAS" -gt 1 ] && NAME="$SERVER_NAME-$i"; RPORT=$((VLLM_PORT_BASE + i))
    until [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://localhost:$RPORT/health" || true)" = 200 ]; do
      if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then say "ERROR: server container $NAME exited"; exit 1; fi
      if [ $(( $(date +%s) - t0 )) -gt 5400 ]; then say "ERROR: server not ready after 5400 s"; exit 1; fi
      sleep 10
    done
  done
  say "server ready after $(( $(date +%s) - t0 )) s"
  if [ "$ROUTED" = 1 ]; then
    # nginx session router: each X-Session-ID (one conversation) is pinned to one replica / DP rank
    RCONF="$RUN_DIR/server_configs/nginx_dp_router.conf"
    if [ "$REPLICAS" -gt 1 ]; then
      NSPLIT=$REPLICAS; UPS=""; for ((i = 0; i < REPLICAS; i++)); do UPS+="  upstream r$i { server 127.0.0.1:$((VLLM_PORT_BASE + i)); keepalive 512; keepalive_timeout 2s; }"$'\n'; done
      TARGET='$replica'; HDR=""; PASS='http://$replica'; PFX="r"
    else
      NSPLIT=$DP; UPS="  upstream r0 { server 127.0.0.1:$VLLM_PORT_BASE; keepalive 512; keepalive_timeout 2s; }"$'\n'
      TARGET='$dp_rank'; HDR='      proxy_set_header X-data-parallel-rank $dp_rank;'; PASS="http://r0"; PFX=""
    fi
    SPLIT=""; for ((r = 0; r < NSPLIT - 1; r++)); do SPLIT+="    $(awk -v d="$NSPLIT" 'BEGIN { printf "%.2f", 100 / d }')% ${PFX}${r};"$'\n'; done
    SPLIT+="    * ${PFX}$((NSPLIT - 1));"
    read -r -d '' CONF <<'NGX' || true
worker_processes auto;
error_log /logs/nginx_dp_router_error.log warn;
events { worker_connections 16384; }
http {
  log_format dp '$msec $http_x_session_id @TARGET@ $status $request_time';
  access_log /logs/nginx_dp_router.log dp;
  split_clients "${http_x_session_id}" @TARGET@ {
@SPLIT@
  }
@UPS@
  server {
    listen @PORT@;
    location / {
      proxy_pass @PASS@;
      proxy_http_version 1.1;
      proxy_set_header Connection "";
@HDR@
      proxy_buffering off;
      proxy_request_buffering off;
      proxy_read_timeout 86400s;
      proxy_send_timeout 86400s;
      client_max_body_size 0;
    }
  }
}
NGX
    CONF="${CONF//@TARGET@/$TARGET}"; CONF="${CONF//@SPLIT@/$SPLIT}"; CONF="${CONF//@UPS@/$UPS}"
    CONF="${CONF//@PORT@/$PORT}"; CONF="${CONF//@PASS@/$PASS}"; CONF="${CONF//@HDR@/$HDR}"
    printf '%s\n' "$CONF" > "$RCONF"
    if [ "$ROUTER" = haproxy ] && [ "$REPLICAS" -gt 1 ]; then
      # load-aware sticky router instead of split_clients: new conversation -> least in-flight replica, then pinned
      bash "$REPO/scripts/haproxy_router.sh" "$PORT" "$SERVER_NAME-router" "$RUN_DIR/server_configs" \
        $(for ((i = 0; i < REPLICAS; i++)); do echo $((VLLM_PORT_BASE + i)); done)
      ( docker logs -f "$SERVER_NAME-router" > "$RUN_DIR/server_configs/haproxy_router.log" 2>&1 & )
    else
      docker run -d --name "$SERVER_NAME-router" --network host --ulimit nofile=1048576:1048576 -v "$RCONF:/etc/nginx/nginx.conf:ro" -v "$RUN_DIR/server_configs:/logs" "$ROUTER_IMAGE" >/dev/null
    fi
    t1=$(date +%s)
    until [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://localhost:$PORT/health" || true)" = 200 ]; do
      if ! docker ps --format '{{.Names}}' | grep -qx "$SERVER_NAME-router"; then say "ERROR: router exited (see server_configs/nginx_dp_router_error.log or haproxy_router.log)"; exit 1; fi
      if [ $(( $(date +%s) - t1 )) -gt 120 ]; then say "ERROR: router not healthy after 120 s"; exit 1; fi
      sleep 2
    done
    say "router ($ROUTER) healthy on :$PORT ($NSPLIT upstream(s) by X-Session-ID)"
  fi
fi
SERVER_READY=$(ts)

# ── provenance ──────────────────────────────────────────────────────────────
{
  echo "host: $(hostname)  $(ts)"
  echo "image: $IMAGE"
  DIG=$(docker image inspect -f '{{range .RepoDigests}}{{.}} {{end}}' "$IMAGE" 2>/dev/null | awk '{print $1}')
  echo "image_digest: ${DIG:-none (locally built image: see image_id)}"
  echo "image_id: $(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo unknown)"
  echo "image_patches: $(docker image inspect -f '{{index .Config.Labels "org.krai.mlperf.patches"}}' "$IMAGE" 2>/dev/null || true)"
  echo "image_overlay_sha: $(docker image inspect -f '{{index .Config.Labels "org.krai.mlperf.overlay_sha"}}' "$IMAGE" 2>/dev/null || true)"
  echo "runtime_overlays: ${PATCH_IDS:-none}"
  echo "dataset_sha256: $(sha256sum "$DATASET" 2>/dev/null | cut -c1-64)"
  echo "workspace: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$REPO" diff --quiet -- . ':!docs/tp4_experiment_log.md' 2>/dev/null || echo '-dirty')"   # the experiment log is an output fast_bench appends to, not an input
  echo "server_args: ${SERVER_ARGS[*]:-none}"
  echo "layout: TP=$TP DP=$DP replicas=$REPLICAS router=$ROUTED router_kind=$ROUTER gpus=$GPUS"
  echo "client: mode=$MODE trajectories=$([ -n "$TEMPLATE" ] && echo "$TRAJ" || echo "fast-config") template=${TEMPLATE:-none}"
  echo "extra_env: ${ENVS[*]:-none}"
} > "$RUN_DIR/server_configs/provenance.txt"

# ── network baseline (ER §2.1.1): 20 sequential GET /health round trips through the client-facing port ─
if [ -n "$TEMPLATE" ]; then
  for i in $(seq 1 20); do curl -s -o /dev/null -w '%{time_total}\n' --max-time 10 "http://localhost:$PORT/health"; done > "$RUN_DIR/server_configs/net_baseline_s.txt"
  say "net baseline: $(awk '{s+=$1} END {printf "mean %.4f s over %d probes", s/NR, NR}' "$RUN_DIR/server_configs/net_baseline_s.txt")"
fi

# ── warmup (rules §6.3: every request before TEST_STARTED is a warmup request; declared in point.yaml) ─────
# FULL runs: scripts/warmup_replicas.py warms every replica on its own port with synthetic prompts and logs each request
# (server_configs/warmup_requests.jsonl + warmup_summary.json); preflight then sends nothing. Fast runs keep preflight's
# single warm request unless WARMUP=1, so their numbers stay comparable with the earlier fast-loop log.
WARMUP="${WARMUP:-$([ -n "$TEMPLATE" ] && echo 1 || echo 0)}"
if [ "$WARMUP" = 1 ]; then
  if [ "$ROUTED" = 1 ]; then NP=$REPLICAS; [ "$DP_ROUTER" = 1 ] && NP=1; RPORTS=$(seq "$VLLM_PORT_BASE" $((VLLM_PORT_BASE + NP - 1)) | tr '\n' ' '); RARG=(--router-port "$PORT")
  else RPORTS=$PORT; RARG=(); fi
  say "warmup start (replica ports $RPORTS)"
  python3 "$REPO/scripts/warmup_replicas.py" "$RUN_DIR/server_configs" "${RARG[@]}" --replica-ports $RPORTS 2>&1 | tee -a "$RUN_DIR/fast_bench.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { say "warmup failed"; exit 1; }
  say "warmup done"
fi

# ── preflight ───────────────────────────────────────────────────────────────
PREFLIGHT_WARM=$([ "$WARMUP" = 1 ] && echo 0 || echo 1) TOK_DIR="$TOK_DIR" CLIENT_IMAGE="$CLIENT_IMAGE" bash "$REPO/scripts/preflight.sh" "$PORT" 2>&1 | tee -a "$RUN_DIR/fast_bench.log"
[ "${PIPESTATUS[0]}" = 0 ] || { say "preflight failed"; exit 1; }

# ── client ──────────────────────────────────────────────────────────────────
CLIENT_T0=$(ts); say "client start (timeout ${CLIENT_TIMEOUT}s)"
docker run --rm --network host --shm-size 64g --ulimit nofile=1048576:1048576 \
  -v "$DATASET:/data/dataset.jsonl:ro" -v "$RUN_DIR:/results" -v "$TOK_DIR:/tokenizer:ro" \
  -v "$RUN_DIR/server_configs/bench_config_resolved.yaml:/bench_config.yaml:ro" \
  -e SWEBENCH_SERVICE_AUTH_TOKEN="${SWEBENCH_SERVICE_AUTH_TOKEN:-}" \
  "$CLIENT_IMAGE" inference-endpoint benchmark from-config -c /bench_config.yaml --mode "$MODE" --timeout "$CLIENT_TIMEOUT" \
  2>&1 | tr '\r' '\n' | grep -v 'unauthenticated requests to the HF Hub' > "$RUN_DIR/benchmark_client.log" || true
CLIENT_T1=$(ts); say "client done"

# ── summary ─────────────────────────────────────────────────────────────────
SERVER_LOG="$RUN_DIR/server_configs/model_server.log"
[ -s "$SERVER_LOG" ] || [ "$REPLICAS" -gt 1 ] || docker logs --since "$CLIENT_T0" "$(docker ps --format '{{.Names}}' | grep -E "^($SERVER_NAME|vllm-)" | head -1)" > "$SERVER_LOG" 2>&1 || true
python3 - "$RUN_DIR/benchmark_client.log" "$RUN_DIR/server_configs" "$CLIENT_T0" "$CLIENT_T1" "$RUN_DIR/summary.txt" << 'PY'
import re, sys, glob, datetime as dt, statistics as st, collections
clog, sdir, t0, t1, out = sys.argv[1:6]
# all server logs (single server: model_server.log; replicas: model_server_tp*_dp*_nr*_<i>.log) summed per timestamp
slogs = sorted(glob.glob(f"{sdir}/model_server*.log"))
t0 = dt.datetime.strptime(t0, "%Y-%m-%dT%H:%M:%SZ"); t1 = dt.datetime.strptime(t1, "%Y-%m-%dT%H:%M:%SZ")
c = open(clog, errors="replace").read()
g = lambda k: (re.findall(rf"INFO - +{k}: ([^\n]+)", c) or ["n/a"])[-1].strip()
cl = {k: g(k) for k in ["Duration", "QPS", "TPS", "E2E average interactivity", "Total samples succeeded", "Total samples dropped", "OSL per-turn mean \\(accuracy\\)"]}
tmpl_fail = "apply_chat_template failed" in c
gen, run, acc = [], [], []
pat = re.compile(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) \[.*?Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs")
pacc = re.compile(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) \[.*?Mean acceptance length: ([\d.]+)")
steady0 = t0 + dt.timedelta(seconds=300)
per_t = collections.defaultdict(lambda: [0.0, 0, 0])   # 10-s bucket -> [sum gen, sum running, n logs]
for slog in slogs:
    for line in open(slog, errors="replace"):
        for rx, bucket in ((pat, "g"), (pacc, "a")):
            m = rx.search(line)
            if not m: continue
            mo, d, H, M, S = map(int, m.groups()[:5]); t = dt.datetime(t0.year, mo, d, H, M, S)
            if not (steady0 <= t <= t1): continue
            if bucket == "g":
                gt, rr = float(m.group(6)), int(m.group(7))
                if rr > 0:
                    k = int((t - steady0).total_seconds()) // 10
                    per_t[k][0] += gt; per_t[k][1] += rr; per_t[k][2] += 1
            else: acc.append(float(m.group(6)))
for k in sorted(per_t):
    g_, r_, n_ = per_t[k]
    if n_ == len(slogs) or len(slogs) == 1: gen.append(g_); run.append(r_)   # only buckets where every replica reported
mean = lambda x: st.mean(x) if x else float("nan")
per_stream = mean(gen) / mean(run) if gen and run else float("nan")
lines = [f"client: " + ", ".join(f"{k}={v}" for k, v in cl.items()),
         f"client: chat_template_fallback={'YES' if tmpl_fail else 'no'}",
         f"server steady window ({len(gen)} samples, from t0+300s): gen_tok_s={mean(gen):.0f} running={mean(run):.1f} per_stream_tok_s={per_stream:.1f} accept_len={mean(acc):.2f}"]
open(out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
open(out + ".row", "w").write(f"| {mean(gen):.0f} | {per_stream:.1f} | {mean(acc):.2f} | {cl['E2E average interactivity']} | {cl['TPS']} | {cl['Total samples succeeded']} |")
PY
ROW=$(cat "$RUN_DIR/summary.txt.row")
EXTRA="$(printf '%s ' "${SERVER_ARGS[@]:-}" | sed 's/|/\\|/g')"
echo "| $(date -u +%Y-%m-%d) | $TAG | C$C TP$TP | ${EXTRA:-—} | patches=$PATCH_IDS | $SERVER_READY | $CLIENT_T0 → $CLIENT_T1 $ROW ${NOTE:-} | $RUN_DIR |" | sed 's/-v //g' >> "$LOG"
say "summary in $RUN_DIR/summary.txt; row appended to $LOG"
