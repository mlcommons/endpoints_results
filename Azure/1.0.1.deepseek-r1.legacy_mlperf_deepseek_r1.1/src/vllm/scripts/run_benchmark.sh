#!/usr/bin/env bash
# DeepSeek-R1 MLPerf Endpoints v1.0 benchmark on 1 node 8x MI300X: the dedicated Offline point by default,
# or a fixed-concurrency point (CONCURRENCY). Runs one vLLM server on all 8 GPUs (port 8000) in one of two
# configurations (SERVER), both with the model's native MTP head for speculative decoding:
#
#   SERVER=dp8 (default; Offline and c192-c2048): attention data-parallel over 8 ranks + expert
#       parallelism over the 8 GPUs (vLLM --data-parallel-size 8 --tensor-parallel-size 1
#       --enable-expert-parallel) with MoRI for the MoE token exchange (--all2all-backend mori_high_throughput),
#       FP8 KV cache, MTP (1 speculative token), full graphs for decode-only batches up to 1,152 tokens, MLA's
#       absorbed BMMs in BF16 (VLLM_ROCM_USE_AITER_FP8BMM=0), AITER FP8 block-scale GEMM kernels tuned on MI300X
#       for the TP1 shapes (aiter_configs/), o_proj on AITER's pre-shuffled-weight GEMM and the MoE skipping its
#       padding rows (the two vllm_patch/ files), and the shared expert on a second stream
#       (VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD). MLPerf counts it as one 8-GPU replica: TP1 EP8 DP1
#       (rules §4.5.3).
#   SERVER=tp8 (submitted c32 and c45): tensor parallel over 8 GPUs, FP8 KV cache, MTP
#       (1 speculative token), full graphs for decode-only batches; none of the dp8-only settings above.
#
# vLLM image vllm/vllm-openai-rocm:v0.31.0. SERVER=dp8 mounts two small vLLM source patches over the image's
# files (vllm_patch/, read-only; each has a .diff against the image) and two AITER kernel tables; SERVER=tp8
# runs the image unpatched. Every setting is a vLLM argument, an environment variable or a mounted file, and
# all of them are recorded per point.
#
# Usage:
#   ACCURACY=1 ./scripts/run_benchmark.sh                                   # dedicated Offline + accuracy
#   ACCURACY=1 CONCURRENCY=2048 ./scripts/run_benchmark.sh                  # fixed concurrency + accuracy
#              CONCURRENCY=1536 ./scripts/run_benchmark.sh                  # performance only
#   ACCURACY=1 CONCURRENCY=32 SERVER=tp8 ./scripts/run_benchmark.sh         # submitted c32 configuration
#   N_SAMPLES=8776 CONCURRENCY=...                                          # 2 passes (multiple of 4,388)
#   KEEP_SERVER=1 ...        # keep the server (and lcb-service) running afterwards; a later run with the
#                            # same SERVER settings reuses it instead of restarting (run_pareto.sh does this)
#   KV_CACHE_DTYPE=auto ...  # BF16 KV cache instead of FP8 (e.g. if a TP8 point misses the accuracy gate)
#   A2A=allgather_reducescatter ...   # (dp8) vLLM's default MoE token exchange instead of MoRI, e.g. on a node
#                            # where the MoRI server does not start; a few percent slower. Results go to
#                            # results/<tag>_a2a<backend>/
#   MODEL_HOST=/path/to/DeepSeek-R1 ...    # another verified copy (scripts/download_model.sh)
#   DRY_RUN=1 ...            # prepare the client, dataset, evaluator and run config, then stop (no GPU use)
#   NCCL_TOPO_FILE=/path ... # RCCL topology for nodes whose GPU links RCCL misreads (scripts/fix_rccl_topology.sh
#                            # writes it); mounted into the server and recorded with the launch
#   PROFILE_DIR=/path ...    # (diagnose.sh) start the server with the torch profiler, idle until
#                            # POST /start_profile; traces go to PROFILE_DIR. Not for submission runs.
#   TAG_SUFFIX=_x ...        # results/<tag>_x and logs/*_<tag>_x_* instead of results/<tag> (diagnose.sh: _diag)
#
# With ACCURACY=1 the client runs `--mode both` with deepseek_r1_accuracy.yaml: the performance phase, then
# the accuracy phase (the same 4,388 prompts) on the same server at the same concurrency, as MLPerf
# Endpoints v1.0 requires (§4.3), scored with the MLPerf DeepSeek-R1 evaluator. LiveCodeBench answers are
# run in a locked-down container (lcb-service). ACCURACY=0 runs deepseek_r1_perf.yaml with `--mode perf`.
# Results go to results/<offline|conc<C>>_<dp8|tp8>/ (overwritten by a rerun).
set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SETUPS=$(cd "$(dirname "$0")/.." && pwd)
DATA_DIR=${DATA_DIR:-$SETUPS/data}
# MLPerf Endpoints client: an unmodified checkout of ENDPOINTS_COMMIT (rules §2.1.1). Keep it (and DATA_DIR)
# on local disk: from a network home directory the client's workers can miss their start-up timeout.
ENDPOINTS_DIR=${ENDPOINTS_DIR:-$DATA_DIR/endpoints}
ENDPOINTS_COMMIT=8ec2d58                                       # mlcommons/endpoints commit used for our results
DATASET_REL=examples/07_DeepSeekR1_Example/data/deepseek_r1_eval.parquet   # MLPerf DeepSeek-R1 set, in the client repo (git LFS)
DATASET_PARQUET=$DATA_DIR/deepseek_r1_eval.parquet
EVAL_DIR=$ENDPOINTS_DIR/src/inference_endpoint/evaluation/legacy_mlperf_deepseek_r1
MODEL_HOST=${MODEL_HOST:-$DATA_DIR/DeepSeek-R1}
MODEL_REVISION=56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad
ACCURACY=${ACCURACY:-0}
if [[ "$ACCURACY" == 1 ]]; then CONFIG=$SETUPS/deepseek_r1_accuracy.yaml MODE=both
elif [[ "$ACCURACY" == 0 ]]; then CONFIG=$SETUPS/deepseek_r1_perf.yaml MODE=perf
else echo "ACCURACY must be 0 or 1" >&2; exit 1; fi
LCB_IMAGE=${LCB_IMAGE:-ghcr.io/mlcommons/endpoints:9d749906-livecodebench}   # LiveCodeBench scoring service
LCB_CONTAINER=dsr1-lcb-service
LOG_DIR=$SETUPS/logs
export UV_CACHE_DIR=${UV_CACHE_DIR:-$DATA_DIR/uv-cache}           # local disk: a shared NFS cache races between nodes
# The client scores accuracy with `uv run --project <evaluator>`. Without UV_FROZEN, uv rewrites the evaluator's
# uv.lock (at 8ec2d58 it does not match the evaluator's requires-python), which leaves the checkout modified
# and stops the next point. Frozen, uv uses the shipped lock: the same packages on Python 3.12.
export UV_FROZEN=1
# The accuracy scorer downloads the public DeepSeek-R1 tokenizer from Hugging Face. Send no token: a stale or
# expired one (HF_TOKEN, ~/.cache/huggingface/token) makes that download fail with 401, although none is needed.
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

# ---------------------------------------------------------------------------
# Server settings
# ---------------------------------------------------------------------------
CONTAINER=dsr1-vllm
IMAGE=vllm/vllm-openai-rocm:v0.31.0
IMAGE_DIGEST=sha256:749f6f3f944f12af49966ac523c1f8573e4b229594b541954bd5f879b4496b1f   # the image our results used
SERVER=${SERVER:-dp8}
KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-fp8_e4m3}
NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-1}
SERVED_NAME=deepseek-ai/DeepSeek-R1
PORT=8000
READY_TIMEOUT_S=${READY_TIMEOUT_S:-3600}                         # first load of the 689 GB checkpoint from disk can take ~30 min
KEEP_SERVER=${KEEP_SERVER:-0}
A2A=${A2A:-mori_high_throughput}                                 # SERVER=dp8's MoE token exchange (--all2all-backend)
AITER_CFG=/usr/local/lib/python3.12/dist-packages/aiter/configs/model_configs
VLLM_PY=/usr/local/lib/python3.12/dist-packages/vllm             # the image's vLLM sources (vllm_patch/ files go here)

# Environment and vLLM arguments of each configuration (identical to the runs behind our results).
env_args=(-e VLLM_ROCM_USE_AITER=1 -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600)
mount_args=()
case $SERVER in
  dp8)
    # The shared expert on a second stream; MLA's absorbed W_UK / W_UV BMMs in BF16 (AITER's FP8 BMM is slower and
    # less exact); o_proj (7168 x 16384) on the pre-shuffled-weight GEMM and the MoE skipping its padding rows,
    # both switched on for the vllm_patch/ files mounted below.
    env_args+=(-e VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=1024)
    env_args+=(-e VLLM_ROCM_USE_AITER_FP8BMM=0)
    env_args+=(-e DSR1_BPRESHUFFLE_SHAPES=7168:16384)
    env_args+=(-e DSR1_MOE_SKIP_PADDING=1)
    mount_args=(-v "$SETUPS/aiter_configs/a8w8_blockscale_tuned_gemm_dsr1_tp1.csv:$AITER_CFG/a8w8_blockscale_tuned_gemm_dsr1_tp1.csv:ro"
                -v "$SETUPS/aiter_configs/a8w8_blockscale_bpreshuffle_tuned_gemm_dsr1_tp1.csv:$AITER_CFG/a8w8_blockscale_bpreshuffle_tuned_gemm_dsr1_tp1.csv:ro"
                -v "$SETUPS/vllm_patch/scaled_mm_aiter.py:$VLLM_PY/model_executor/kernels/linear/scaled_mm/aiter.py:ro"
                -v "$SETUPS/vllm_patch/fused_moe_layer.py:$VLLM_PY/model_executor/layers/fused_moe/layer.py:ro")
    vllm_args=(--tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel --all2all-backend "$A2A"
               --kv-cache-dtype "$KV_CACHE_DTYPE" --block-size 64 --gpu-memory-utilization 0.95
               --max-num-batched-tokens 16384)
    graph_args=(--compilation-config.cudagraph_mode=FULL_DECODE_ONLY --compilation-config.max_cudagraph_capture_size=1152)
    ;;
  tp8)
    vllm_args=(--tensor-parallel-size 8
               --kv-cache-dtype "$KV_CACHE_DTYPE" --block-size 64 --gpu-memory-utilization 0.95
               --max-num-batched-tokens 16384)
    graph_args=(--compilation-config.cudagraph_mode=FULL_DECODE_ONLY)
    ;;
  *) echo "SERVER must be dp8 or tp8" >&2; exit 1 ;;
esac
for m in "${mount_args[@]}"; do   # docker would mount an empty folder in place of a missing file
  [[ "$m" == -v || "${m%%:*}" != "$SETUPS"/* || -f "${m%%:*}" ]] ||
    { echo "Missing ${m%%:*} (incomplete checkout of this repository?)" >&2; exit 1; }
done
# RCCL: a topology file for nodes whose GPU-to-GPU links RCCL misreads (e.g. VMs with virtual-function GPUs);
# NCCL_DEBUG and NCCL_DEBUG_SUBSYS only add RCCL's own log lines to the server log.
TOPO_SHA256=
if [[ -n "${NCCL_TOPO_FILE:-}" ]]; then
  [[ -f "$NCCL_TOPO_FILE" ]] || { echo "NCCL_TOPO_FILE=$NCCL_TOPO_FILE is not a file" >&2; exit 1; }
  TOPO_SHA256=$(sha256sum "$NCCL_TOPO_FILE" | cut -d' ' -f1)   # recorded with the launch; write_disclosures.py checks it
  env_args+=(-e NCCL_TOPO_FILE=/rccl_topo.xml)
  mount_args+=(-v "$(realpath "$NCCL_TOPO_FILE"):/rccl_topo.xml:ro")
fi
for v in NCCL_DEBUG NCCL_DEBUG_SUBSYS; do
  if [[ -n "${!v:-}" ]]; then env_args+=(-e "$v=${!v}"); fi
done
spec_args=()
if (( NUM_SPEC_TOKENS > 0 )); then
  spec_args=(--speculative-config.method=mtp --speculative-config.num_speculative_tokens="$NUM_SPEC_TOKENS")
fi
profile_args=()
if [[ -n "${PROFILE_DIR:-}" ]]; then   # 30 engine steps per POST /start_profile, GPU kernels only
  mkdir -p "$PROFILE_DIR"
  mount_args+=(-v "$PROFILE_DIR:/profiles")
  profile_args=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/profiles","torch_profiler_with_stack":false,"torch_profiler_record_shapes":false,"ignore_frontend":true,"max_iterations":30}')
fi
serve_args=(/model --served-model-name "$SERVED_NAME" --port "$PORT" "${vllm_args[@]}" "${spec_args[@]}"
            "${graph_args[@]}" --trust-remote-code --no-enable-prefix-caching "${profile_args[@]}")
# One label identifies the launch (image, environment, mounts, arguments); a kept server is reused only if it matches.
LAUNCH_ID=$(printf '%s\n' "$IMAGE" "${env_args[@]}" "${mount_args[@]}" "${serve_args[@]}" "$MODEL_HOST" "$TOPO_SHA256" | sha1sum | cut -c1-16)

TS=$(date +%Y%m%d_%H%M%S)
CONCURRENCY=${CONCURRENCY:-}                                    # empty = dedicated Offline
N_SAMPLES=${N_SAMPLES:-4388}                                    # one pass over the 4,388 prompts
RUN_TAG=$([[ -n "$CONCURRENCY" ]] && echo "conc$CONCURRENCY" || echo offline)_$SERVER
[[ "$KV_CACHE_DTYPE" != fp8_e4m3 ]] && RUN_TAG=${RUN_TAG}_kv$KV_CACHE_DTYPE
(( NUM_SPEC_TOKENS != 1 )) && RUN_TAG=${RUN_TAG}_mtp$NUM_SPEC_TOKENS
[[ "$SERVER" == dp8 && "$A2A" != mori_high_throughput ]] && RUN_TAG=${RUN_TAG}_a2a$A2A
RUN_TAG=$RUN_TAG${TAG_SUFFIX:-}
RESULT_DIR=$SETUPS/results/$RUN_TAG
RUN_CONFIG=$LOG_DIR/$(basename "$CONFIG" .yaml)_${RUN_TAG}_$TS.yaml
mkdir -p "$LOG_DIR" "$DATA_DIR"
log() { echo "[$(date +%H:%M:%S)] $*"; }

if (( N_SAMPLES % 4388 != 0 || N_SAMPLES == 0 )); then
  echo "N_SAMPLES=$N_SAMPLES is not a whole number of passes over the 4,388 prompts (rules §6.4)" >&2
  exit 1
fi
if ! grep -qxF "$(realpath "$MODEL_HOST" 2>/dev/null) deepseek-ai/DeepSeek-R1 $MODEL_REVISION" "$DATA_DIR/model_verified.txt" 2>/dev/null; then
  echo "No verified DeepSeek-R1 at $MODEL_HOST: run ./scripts/download_model.sh first (with the same MODEL_HOST and DATA_DIR)." >&2
  exit 1
fi
# A model folder of symlinks (e.g. into a read-only share): mount the link targets' folders at the same paths.
for d in $(find "$MODEL_HOST" -maxdepth 1 -type l -exec readlink -f {} \; | xargs -r -n1 dirname | sort -u); do
  mount_args+=(-v "$d:$d:ro")
done
if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
  log "Pulling $IMAGE"
  docker pull "$IMAGE"
fi
if ! docker image inspect --format '{{join .RepoDigests " "}}' "$IMAGE" | grep -q "$IMAGE_DIGEST"; then
  log "WARNING: $IMAGE is not the image our results used ($IMAGE_DIGEST); results may differ, and the vllm_patch/ files (SERVER=dp8) are made for that image's vLLM"
fi

# ---------------------------------------------------------------------------
# 1. The benchmark client, its DeepSeek-R1 dataset and evaluator, and the run config.
# ---------------------------------------------------------------------------
if [[ ! -d "$ENDPOINTS_DIR/.git" ]]; then
  log "Cloning mlcommons/endpoints ($ENDPOINTS_COMMIT) to $ENDPOINTS_DIR"
  GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/mlcommons/endpoints.git "$ENDPOINTS_DIR"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$ENDPOINTS_DIR" checkout -q "$ENDPOINTS_COMMIT"
fi
# Refuse a client that is not exactly ENDPOINTS_COMMIT with no edits to tracked files.
if [[ "$(git -C "$ENDPOINTS_DIR" rev-parse HEAD)" != "$(git -C "$ENDPOINTS_DIR" rev-parse "$ENDPOINTS_COMMIT^{commit}")" ]] ||
   [[ -n "$(git -C "$ENDPOINTS_DIR" status --porcelain --untracked-files=no)" ]]; then
  echo "$ENDPOINTS_DIR is not an unmodified checkout of $ENDPOINTS_COMMIT:" >&2
  git -C "$ENDPOINTS_DIR" status --short --untracked-files=no >&2
  exit 1
fi
log "Syncing the client environment"
(cd "$ENDPOINTS_DIR" && uv sync --frozen -q)
CLI=$ENDPOINTS_DIR/.venv/bin/inference-endpoint

# The dataset parquet is a git-LFS object in the client repo. Fetch it into DATA_DIR (checked against the
# LFS pointer's sha256) and point the client at it, so the checkout stays unmodified without git-lfs.
if [[ ! -f "$DATASET_PARQUET" ]]; then
  read -r oid size < <(git -C "$ENDPOINTS_DIR" show "HEAD:$DATASET_REL" | awk '/^oid sha256:/ { o = substr($2, 8) } /^size / { s = $2 } END { print o, s }')
  [[ -n "$oid" ]] || { echo "$DATASET_REL in the client repo is not a git-LFS pointer" >&2; exit 1; }
  log "Downloading the MLPerf DeepSeek-R1 dataset ($size bytes) to $DATASET_PARQUET"
  curl -fsSL -o "$DATASET_PARQUET.part" \
    "https://media.githubusercontent.com/media/mlcommons/endpoints/$(git -C "$ENDPOINTS_DIR" rev-parse HEAD)/$DATASET_REL"
  [[ "$(sha256sum "$DATASET_PARQUET.part" | cut -d' ' -f1)" == "$oid" ]] ||
    { echo "Dataset download does not match the LFS pointer (sha256 $oid)" >&2; exit 1; }
  mv "$DATASET_PARQUET.part" "$DATASET_PARQUET"
fi
export LEGACY_MLPERF_DEEPSEEK_R1_DATASET=$DATASET_PARQUET

# The evaluator (its own venv, plus the prm800k and LiveCodeBench graders at pinned commits) is set up once;
# a setup that did not finish (e.g. an interrupted clone) is removed and redone.
EVAL_READY=$DATA_DIR/.dsr1_evaluator_ready
if [[ "$ACCURACY" == 1 && "$(cat "$EVAL_READY" 2>/dev/null)" != "$ENDPOINTS_COMMIT $EVAL_DIR" ]]; then
  log "Setting up the MLPerf DeepSeek-R1 evaluator (once)"
  rm -rf "$EVAL_DIR/mlperf_eval/submodules"
  (cd "$EVAL_DIR" && uv sync --frozen -q && source .venv/bin/activate && bash setup_eval.sh) > "$LOG_DIR/setup_eval_$TS.log" 2>&1 ||
    { tail -20 "$LOG_DIR/setup_eval_$TS.log"; echo "Evaluator setup failed; see $LOG_DIR/setup_eval_$TS.log" >&2; exit 1; }
  echo "$ENDPOINTS_COMMIT $EVAL_DIR" > "$EVAL_READY"
fi

# The run config: the template with this machine's paths, the load pattern and the sample count.
"$ENDPOINTS_DIR/.venv/bin/python" - "$CONFIG" "$RUN_CONFIG" "$MODEL_HOST" "$RESULT_DIR" "$N_SAMPLES" "$CONCURRENCY" <<'PY'
import sys, yaml
src, dst, model, result, n, conc = sys.argv[1:]
cfg = yaml.safe_load(open(src))
cfg["model_params"]["tokenizer_name"] = model
cfg["report_dir"] = result + "/"
cfg["settings"]["runtime"]["n_samples_to_issue"] = int(n)
if conc:
    cfg["type"] = "online"
    cfg["name"] = f"deepseek-r1-conc{conc}"
    cfg["settings"]["load_pattern"] = {"type": "concurrency", "target_concurrency": int(conc)}
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
PY
log "Validating $RUN_CONFIG"
"$CLI" validate-yaml --config "$RUN_CONFIG" > /dev/null
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  log "DRY_RUN: client, dataset$([[ "$ACCURACY" == 1 ]] && echo ', evaluator') and run config are ready; no server started"
  echo "Server it would launch (SERVER=$SERVER, image $IMAGE):"
  echo "  environment: $(printf '%s ' "${env_args[@]}" | sed 's/-e //g')"
  echo "  mounts:      $MODEL_HOST:/model:ro $(printf '%s ' "${mount_args[@]}" | sed 's/-v //g')"
  echo "  vLLM args:   ${serve_args[*]}"
  echo "  run config:  $RUN_CONFIG -> results in $RESULT_DIR"
  exit 0
fi

# ---------------------------------------------------------------------------
# 2. The server: reuse a kept one with the same launch, else start a new one.
# ---------------------------------------------------------------------------
running_launch=$(docker inspect -f '{{if .State.Running}}{{index .Config.Labels "mlperf.launch"}}{{end}}' "$CONTAINER" 2>/dev/null || true)
REUSE=0
if [[ "$running_launch" == "$LAUNCH_ID" ]] && curl -sf "localhost:$PORT/v1/models" | grep -q "\"$SERVED_NAME\""; then
  REUSE=1
  log "Reusing the running $CONTAINER (same launch $LAUNCH_ID)"
else
  if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    log "Removing the existing $CONTAINER (another launch)"
    docker logs "$CONTAINER" > "$LOG_DIR/vllm_server_previous_$TS.log" 2>&1 || true
    docker rm -f "$CONTAINER" > /dev/null
    for _ in $(seq 60); do   # VRAM is released a little after the container goes
      rocm-smi --showmemuse --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /card/ && $2 + 0 > 5 { b = 1 } END { exit !b }' || break
      sleep 5
    done
  fi
  # Fail early if another process serves on the port or uses the GPUs (e.g. another user's job).
  if ss -ltnH | awk '{ print $4 }' | grep -q ":$PORT\$"; then
    echo "Port $PORT is already in use by another process:" >&2; ss -ltnp 2>/dev/null | grep ":$PORT " >&2 || true
    exit 1
  fi
  busy=$(rocm-smi --showmemuse --csv 2>/dev/null | awk -F, 'NR > 1 && $1 ~ /card/ && $2 + 0 > 5 { print substr($1, 5) }' || true)
  if [[ -n "$busy" ]]; then
    echo "GPU(s) $(echo $busy) already have >5% VRAM in use; wait until they are free:" >&2
    rocm-smi --showmemuse >&2 || true
    exit 1
  fi
fi

cleanup() {
  docker logs "$CONTAINER" > "$LOG_DIR/vllm_server_${RUN_TAG}_$TS.log" 2>&1 || true
  if [[ "$KEEP_SERVER" != 1 ]]; then
    log "Removing $CONTAINER and $LCB_CONTAINER"
    docker rm -f "$CONTAINER" "$LCB_CONTAINER" > /dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [[ "$ACCURACY" == 1 ]] && ! docker inspect -f '{{.State.Running}}' "$LCB_CONTAINER" 2>/dev/null | grep -q true; then
  docker image inspect "$LCB_IMAGE" > /dev/null 2>&1 || { log "Pulling $LCB_IMAGE"; docker pull -q "$LCB_IMAGE" > /dev/null; }
  docker rm -f "$LCB_CONTAINER" > /dev/null 2>&1 || true
  log "Starting $LCB_CONTAINER (LiveCodeBench scoring, hardened)"
  docker run -d --name "$LCB_CONTAINER" --read-only --tmpfs /tmp:rw,noexec,nosuid,size=1g \
    -p 127.0.0.1:13835:13835 --security-opt=no-new-privileges:true \
    --memory=32g --memory-swap=32g --cpus=24 -e LCB_N_WORKERS=16 --pids-limit=4096 --cap-drop=ALL \
    "$LCB_IMAGE" > /dev/null
  for _ in $(seq 60); do curl -sf localhost:13835/info > /dev/null && break; sleep 2; done
  curl -sf localhost:13835/info > /dev/null || { echo "$LCB_CONTAINER does not answer on :13835" >&2; docker logs --tail 20 "$LCB_CONTAINER" >&2; exit 1; }
fi

if [[ "$REUSE" == 0 ]]; then
  log "Launching $CONTAINER: SERVER=$SERVER (${vllm_args[*]:0:6} ...), KV $KV_CACHE_DTYPE, MTP $NUM_SPEC_TOKENS token(s)"
  docker run -d --name "$CONTAINER" --label "mlperf.launch=$LAUNCH_ID" --label "mlperf.server=$SERVER" \
    --network host --ipc host \
    --device /dev/kfd --device /dev/dri --group-add video \
    --security-opt seccomp=unconfined --shm-size 64g \
    "${env_args[@]}" \
    -v "$MODEL_HOST":/model:ro \
    "${mount_args[@]}" \
    "$IMAGE" "${serve_args[@]}" > /dev/null
  log "Waiting for the server (loading the 689 GB checkpoint, then CUDA graph capture; timeout ${READY_TIMEOUT_S}s)"
  start=$SECONDS
  until curl -sf "localhost:$PORT/v1/models" | grep -q "\"$SERVED_NAME\""; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" != true ]]; then
      log "$CONTAINER exited during start-up; last logs:"; docker logs --tail 50 "$CONTAINER" || true; exit 1
    fi
    if (( SECONDS - start > READY_TIMEOUT_S )); then
      log "$CONTAINER not ready after ${READY_TIMEOUT_S}s; last logs:"; docker logs --tail 50 "$CONTAINER" || true; exit 1
    fi
    sleep 10
  done
  log "$CONTAINER ready after $((SECONDS - start))s"
fi

# Record how the server was launched (docker inspect: vLLM arguments, environment, mounts) and this script's
# options. Copied into the run folder as server_configs/servers.json; write_disclosures.py reads it (§8.1, §8.2).
SERVERS_JSON=$LOG_DIR/servers_${RUN_TAG}_$TS.json
python3 "$SETUPS/scripts/record_servers.py" "$SERVERS_JSON" "$IMAGE" \
  SERVER="$SERVER" KV_CACHE_DTYPE="$KV_CACHE_DTYPE" NUM_SPEC_TOKENS="$NUM_SPEC_TOKENS" CONCURRENCY="$CONCURRENCY" \
  N_SAMPLES="$N_SAMPLES" ACCURACY="$ACCURACY" REUSED_SERVER="$REUSE" RCCL_TOPO_SHA256="$TOPO_SHA256" -- "$CONTAINER" ||
  { log "WARNING: could not record the server config (server_configs/servers.json)"; SERVERS_JSON=; }

# ---------------------------------------------------------------------------
# 3. Smoke tests: the client's probe, and one greedy request that a server with broken kernels gets wrong.
# ---------------------------------------------------------------------------
log "Probing :$PORT"
timeout 300 "$CLI" probe --endpoints "http://localhost:$PORT" --model "$SERVED_NAME" --requests 2 > "$LOG_DIR/probe_${RUN_TAG}_$TS.log" 2>&1 ||
  { cat "$LOG_DIR/probe_${RUN_TAG}_$TS.log"; exit 1; }
answer=$(curl -s -m 600 "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' -d '{"model": "deepseek-ai/DeepSeek-R1",
  "prompt": "<｜User｜>What is 17 * 23? Reply with the number only.<｜Assistant｜>", "temperature": 0, "max_tokens": 2000}')
if ! grep -q 391 <<< "$answer"; then
  echo "Smoke test failed: the server did not answer 17 * 23 = 391:" >&2; echo "${answer: -600}" >&2; exit 1
fi
log "Smoke test OK"

# ---------------------------------------------------------------------------
# 4. The benchmark (no client warmup: §6.3.1).
# ---------------------------------------------------------------------------
BENCH_LOG=$LOG_DIR/deepseek_r1_${RUN_TAG}_$TS.log
rm -rf "$RESULT_DIR"
log "Running the benchmark ($RUN_TAG, mode $MODE, $N_SAMPLES requests); log: $BENCH_LOG"
(cd "$ENDPOINTS_DIR" && "$CLI" benchmark from-config -c "$RUN_CONFIG" --mode "$MODE") > "$BENCH_LOG" 2>&1 ||
  { tail -20 "$BENCH_LOG"; log "The client failed; see $BENCH_LOG"; exit 1; }
if [[ -n "$SERVERS_JSON" ]]; then
  mkdir -p "$RESULT_DIR/server_configs"
  cp "$SERVERS_JSON" "$RESULT_DIR/server_configs/servers.json"
fi

# ---------------------------------------------------------------------------
# 5. Key metrics (result_summary.json latencies are in ns) and the accuracy score.
# ---------------------------------------------------------------------------
python3 - "$RESULT_DIR" "${CONCURRENCY:-0}" <<'PY'
import json, sys
from pathlib import Path
run, conc = Path(sys.argv[1]), int(sys.argv[2])
d = json.loads((run / "performance/result_summary.json").read_text())
print("\n========== Key metrics ==========")
print(f"Requests          : {d['n_samples_completed']} completed of {d['n_samples_issued']} ({d.get('n_samples_failed', 0)} failed)")
print(f"System throughput : {d['tps']:.0f} tokens/s ({d['tps'] / 8:.0f} per GPU)")
if conc:
    print(f"Per user          : {d['tps'] / conc:.1f} tokens/s")
med_tpot, med_ttft = (d.get("tpot") or {}).get("median"), (d.get("ttft") or {}).get("median")
print(f"Median TPOT       : {med_tpot / 1e6:.1f} ms" if med_tpot else "Median TPOT       : n/a")
print(f"Median TTFT       : {med_ttft / 1e9:.2f} s" if med_ttft else "Median TTFT       : n/a")
print(f"Duration          : {d['duration_ns'] / 1e9:.0f} s")
acc = run / "accuracy/accuracy_results.json"
if acc.exists():
    for e in json.loads(acc.read_text()).get("accuracy_scores", []):
        if e.get("dataset_type") == "accuracy":
            gate = 80.5446
            print(f"Accuracy          : exact_match {e['score']:.2f} (gate {gate}: {'PASS' if e['score'] >= gate else 'FAIL'}), "
                  f"{e.get('unit_samples')} samples, complete {e.get('complete')}")
PY
