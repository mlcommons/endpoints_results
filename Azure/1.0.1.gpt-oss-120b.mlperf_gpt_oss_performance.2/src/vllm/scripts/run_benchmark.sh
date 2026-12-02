#!/usr/bin/env bash
# GPT-OSS-120B (w-fp8-a-fp8) MLPerf Endpoints benchmark on 1 node 8xMI300X: the
# Offline point by default, or a fixed-concurrency pareto point (CONCURRENCY).
# Runs NUM_GPUS/TP independent vLLM containers with TP GPUs each (ports 8000+).
# The default TP=1 gives 8 independent TP1 engines, like the MLPerf harness
# layout, which bypasses vLLM's DP coordinator; TP=8 gives one server on all GPUs.
#
# Engine args follow the MLPerf Inference v6.1 gpt-oss-120b Offline submission
# on 8x MI300X (vLLM v0.24.0, TP=1 x DP=8), except:
# newer vLLM image (see IMAGE), AITER on (AITER MoE off: its CK fp8 kernel
# can't run gpt-oss's 2880-dim MoE on gfx942), and no --enforce-eager
# (torch.compile + CUDA graphs on).
#
# Usage:
#   ./run_benchmark.sh
#   KEEP_SERVER=1 ./run_benchmark.sh        # keep the vLLM containers after the run
#   READY_TIMEOUT_S=3600 ./run_benchmark.sh # wait longer for server startup
#   NUM_GPUS=4 ./run_benchmark.sh                     # GPUs 0-3 only
#   GPU_IDS=6,7 ./run_benchmark.sh                    # only GPUs 6 and 7
#   DATA_DIR=/big/disk ./run_benchmark.sh       # checkpoint + dataset under another dir
#   MODEL_HOST=/path/to/ckpt ./run_benchmark.sh   # another Quark fp8 checkpoint
#   ACCURACY=1 HF_TOKEN=hf_... ./run_benchmark.sh  # + accuracy run right after, on the same servers
#   ACCURACY=only HF_TOKEN=hf_... ./run_benchmark.sh  # accuracy only (results/offline_<N>x_tp1_accuracy/)
#   CONCURRENCY=32 ./run_benchmark.sh           # fixed-concurrency pareto point instead of Offline
#   CONCURRENCY=32 TP=8 ./run_benchmark.sh      # one TP8 server on all 8 GPUs instead of 8 TP1 servers
#   DP=8 ./run_benchmark.sh                     # one vLLM server with --data-parallel-size 8 (TP1 ranks)
#   DP=8 EP=1 ./run_benchmark.sh                # + expert parallelism (A2A=<backend> to change all-to-all)
#   CONCURRENCY=32 TP=8 SPEC=1 ./run_benchmark.sh  # + EAGLE3 speculative decoding
#   FUSIONS=1 ./run_benchmark.sh                      # extra torch.compile fusion passes (see FUSIONS below)
#   CONCURRENCY=32 PD=1 ./run_benchmark.sh      # prefill/decode disaggregation: 1 prefill + 7 decode GPUs (see PD below)
#   CONCURRENCY=4096 PD=1 PD_REMOTE=<host> ./run_benchmark.sh  # 2 nodes: 8 prefill GPUs here, 8 decode GPUs there, KV over RDMA
#   CONCURRENCY=32 TP=8 PROFILE=1 ./run_benchmark.sh  # torch-profile the kernels, then stop (see PROFILE below)
#
# SPEC=1 adds EAGLE3 speculative decoding with the only drafter MLPerf Endpoints
# v1.0 approves for gpt-oss-120b (rules §2.9.4, approved_drafters.yaml):
# nvidia/gpt-oss-120b-Eagle3-long-context at revision DRAFTER_REVISION, used
# unmodified. It is downloaded to DRAFTER_HOST if missing. NUM_SPEC_TOKENS sets
# the draft length. vLLM's verification keeps outputs identical to the target.
#
# CONCURRENCY=<C> turns the Offline config into a fixed-concurrency one
# (type online, load_pattern concurrency, target_concurrency C) that issues
# N_SAMPLES requests (default: one pass over the 6396-prompt dataset; must be a
# multiple of it, rules §6.4). Results go to results/conc<C>_<N>x_tp1/. With
# ACCURACY=1 the accuracy phases also run at concurrency C, as §4.3 requires.
#
# ACCURACY=1 runs ACC_CONFIG with `--mode both`: the same perf phase, then the
# accuracy datasets (AIME25, GPQA, LiveCodeBench) on the same servers, as
# MLPerf Endpoints v1.0 requires (§4.3). (`--mode acc` alone would send the
# accuracy requests one at a time over a single connection.)
# It needs HF_TOKEN (GPQA is gated on Hugging Face; accept its terms first) and
# an lcb-service image, which runs the generated code for LiveCodeBench scoring
# in a locked-down container. If the image is missing, it is built from the
# endpoints checkout.
#
# The checkpoint comes from quantize_fp8.sh. If missing, the MLPerf perf dataset
# is downloaded from MLCommons and the MLPerf Endpoints client is cloned.
# The YAML's tokenizer, dataset and report_dir paths are replaced with these
# paths in a copy under logs/. Each run overwrites its results dir
# (results/offline_<N>x_tp1/ or results/conc<C>_<N>x_tp1/).
set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SETUPS=$(cd "$(dirname "$0")/.." && pwd)
DATA_DIR=${DATA_DIR:-$SETUPS/data}
# MLPerf Endpoints client: an unmodified checkout of ENDPOINTS_COMMIT (rules
# §2.1.1). Keep it, and its .venv, on local disk: on a network home directory
# the client's tokenizer workers can miss their startup timeout.
ENDPOINTS_DIR=${ENDPOINTS_DIR:-$DATA_DIR/endpoints}
ENDPOINTS_COMMIT=d3c57f2                                      # mlcommons/endpoints commit used for our results
PERF_PARQUET=${PERF_PARQUET:-$DATA_DIR/perf_eval_ref.parquet} # MLPerf gpt-oss-120b perf dataset
ACCURACY=${ACCURACY:-0}
ACC_CONFIG=${ACC_CONFIG:-$SETUPS/gpt_oss_120b_accuracy.yaml}
if [[ "$ACCURACY" == 1 || "$ACCURACY" == only ]]; then
  CONFIG=$ACC_CONFIG
  MODE=both
else
  CONFIG=${CONFIG:-$SETUPS/gpt_oss_120b_perf.yaml}
  MODE=perf
fi
LCB_IMAGE=${LCB_IMAGE:-lcb-service:latest}
LCB_CONTAINER=gpt-oss-lcb-service
LOG_DIR=$SETUPS/logs
MOE_CONFIG_DIR=$SETUPS/moe_configs                            # tuned Triton MoE configs (tune_moe_triton.sh)

# ---------------------------------------------------------------------------
# Server settings
# ---------------------------------------------------------------------------
CONTAINER_PREFIX=gpt-oss-vllm-gpu                             # containers: gpt-oss-vllm-gpu0 .. (one per server)
NUM_GPUS=${NUM_GPUS:-8}                                       # uses GPUs 0 .. NUM_GPUS-1
GPU_IDS=${GPU_IDS:-$(seq -s, 0 $((NUM_GPUS - 1)))}             # or exactly these GPUs
IFS=, read -ra GPU_LIST <<< "$GPU_IDS"
NUM_GPUS=${#GPU_LIST[@]}
TP=${TP:-1}                                                   # tensor-parallel size of each server
DP=${DP:-1}                                                   # vLLM data-parallel size inside each server
# With DP*TP > 1 vLLM shards the MoE across the server's GPUs. By default each
# GPU holds 1/(DP*TP) of every expert (MoE TP); EP=1 (--enable-expert-parallel)
# gives each GPU whole experts instead. A2A picks the token all-to-all backend
# (vLLM default: allgather_reducescatter; e.g. mori_high_throughput on ROCm).
EP=${EP:-0}
A2A=${A2A:-}
# EP_FIX=1 mounts patches/gpt_oss_v0.31_quark_ep.py over vLLM's gpt_oss.py. It
# fixes loading the per-expert Quark checkpoint with EP=1 (stock v0.31.0 fails
# with "size of tensor a (2880) must match ... b (16)").
EP_FIX=${EP_FIX:-0}
# MOE_FUSE=1 mounts patches/moe_fuse/ into vLLM: for decode batches (<= 64
# tokens) the MoE input fp8 quant, w13 GEMM, bias, SwiGLU and the fp8 quant of
# its output run as one Triton kernel, and the MoE output is written straight
# into the layer's output buffer (no copy). Same math; the fused kernel's tile
# sizes differ, so fp32 sums can round differently in the last bit (check
# accuracy). Tiles are tuned for TP1 (N=5760) on MI300X.
MOE_FUSE=${MOE_FUSE:-0}
GPUS_PER_SERVER=$((TP * DP))
NUM_SERVERS=$((NUM_GPUS / GPUS_PER_SERVER))                   # server i uses GPUs i*TP*DP .. (i+1)*TP*DP-1
BASE_PORT=8000                                                # server i serves on BASE_PORT + i
IMAGE=vllm/vllm-openai-rocm:v0.31.0                           # latest vLLM release (MLPerf v6.1 used v0.24.0)
MODEL_HOST=${MODEL_HOST:-$DATA_DIR/gpt-oss-120b-w-fp8-a-fp8-attn-fp8}  # Quark fp8 checkpoint (quantize_fp8.sh)
MODEL=/models/$(basename "$MODEL_HOST")                        # mount path inside the container
SPEC=${SPEC:-0}                                               # 1 = EAGLE3 speculative decoding
NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-3}
LOG_STATS=${LOG_STATS:-0}                                     # 1 = vLLM logs throughput / spec-decode acceptance
# FUSIONS=1 adds torch.compile fusion passes. fuse_rope_kvcache (RoPE + KV cache
# write, ROCm) only takes effect with use_inductor_graph_partition; enable_sp and
# fuse_gemm_comms need TP>1; fuse_rope_kvcache_cat_mla only affects MLA models;
# fuse_act_padding is already on by default for gpt-oss on ROCm.
FUSIONS=${FUSIONS:-0}
# PD=1: prefill/decode disaggregation inside the node. P_SERVERS prefill servers
# with P_TP GPUs each take the first GPUs; the remaining GPUs run decode servers
# with D_TP GPUs each. vLLM's NixlConnector moves each request's KV cache from
# its prefill GPU to its decode GPU (UCX over xGMI), and scripts/pd_proxy.py,
# on BASE_PORT, sends every request to a prefill and then a decode server.
# TP must divide gpt-oss's 64 attention heads, so 7 decode GPUs are 7 TP1
# servers, not one TP7 server.
PD=${PD:-0}
P_SERVERS=${P_SERVERS:-1}
P_TP=${P_TP:-1}
D_TP=${D_TP:-1}
PROXY_CONTAINER=gpt-oss-pd-proxy
# PD_REMOTE=<host> (with PD=1): two-node P/D. This node runs one TP1 prefill
# server per GPU and <host> one TP1 decode server per GPU (the same GPU_IDS).
# <host> must accept passwordless ssh, run Docker, and have DATA_DIR and this
# folder at the same paths (/home is shared). Its NUMA layout is assumed to
# match this node's. KV caches move by GPU-direct RDMA: NIXL's UCX over RoCE
# (UCX_TLS_PD, no TCP fallback), each server on the NIC next to its GPU
# (RDMA_NICS, same names on both nodes). GPU i's NIC is on rail i (its own
# subnet) on both nodes, so prefill server i only sends to decode server i: each pair has its own proxy (port BASE_PORT + i), which also keeps
# a single proxy process from carrying every stream. The smoke test fails if a
# prefill NIC sent no RDMA bytes.
PD_REMOTE=${PD_REMOTE:-}
RDMA_NICS=(rocep6s0f0 rocep35s0f0 rocep67s0f0 rocep102s0f0 rocep134s0f0 rocep163s0f0 rocep195s0f0 rocep230s0f0)
UCX_TLS_PD=${UCX_TLS_PD:-rc,rocm,self}
# PROFILE=1: torch-profile PROFILE_ITERS engine steps of every server, starting
# PROFILE_START_S seconds into the benchmark (steady state). Each server writes
# to $RESULT_DIR/profile/<container>/: a per-rank kernel table sorted by GPU
# time (profiler_out_<rank>.txt) and a trace (*.pt.trace.json.gz; open it in
# https://ui.perfetto.dev). Once every rank has written its profile, the
# benchmark is stopped (its metrics would not be representative anyway) and the
# top kernels of each server's rank 0 are printed. Results go to *_profile/.
PROFILE=${PROFILE:-0}
PROFILE_START_S=${PROFILE_START_S:-180}
PROFILE_ITERS=${PROFILE_ITERS:-200}
DRAFTER_REPO=nvidia/gpt-oss-120b-Eagle3-long-context
DRAFTER_REVISION=633caf45f31288cbb70ee237f7c939db707ecc94     # pinned in approved_drafters.yaml
DRAFTER_HOST=${DRAFTER_HOST:-$DATA_DIR/gpt-oss-120b-Eagle3-long-context}
SERVED_NAME=openai/gpt-oss-120b
READY_TIMEOUT_S=${READY_TIMEOUT_S:-1800}
KEEP_SERVER=${KEEP_SERVER:-0}

# NUMA binding, like the MLPerf harness (numa_helpers.py binds each engine's
# CPUs and memory to the NUMA node closest to its GPU). On a 2-socket 8x MI300X
# node (rocm-smi --showtoponuma): GPU 0-3 -> node 0, GPU 4-7 -> node 1.
GPU_NUMA_NODE=(0 0 0 0 1 1 1 1)
NUMA_CPUS=("$(cat /sys/devices/system/node/node0/cpulist)" "$(cat /sys/devices/system/node/node1/cpulist)")

# Servers: GPUs, TP size, port, role (prefill/decode with PD=1, else empty)
# and host (empty = this node) of server i. Clients connect to the
# FRONT_PORTS: every server, or with PD=1 the proxies on BASE_PORT.. (the
# servers then use the ports after them).
SRV_GPUS=() SRV_TP=() SRV_PORT=() SRV_ROLE=() SRV_HOST=()
PORT_OFFSET=$((PD == 1 ? 1 : 0))
add_servers() {  # add_servers <count> <tp> <role> [<host>]
  local n
  for ((n = 0; n < $1; n++)); do
    SRV_GPUS+=("$(IFS=,; echo "${GPU_LIST[*]:next_gpu:$2 * DP}")")
    SRV_TP+=("$2")
    SRV_PORT+=($((BASE_PORT + PORT_OFFSET + ${#SRV_PORT[@]})))
    SRV_ROLE+=("$3")
    SRV_HOST+=("${4:-}")
    next_gpu=$((next_gpu + $2 * DP))
  done
}
next_gpu=0
if [[ -n "$PD_REMOTE" ]]; then
  if [[ "$PD" != 1 ]] || (( DP != 1 || P_TP != 1 || D_TP != 1 )); then
    echo "PD_REMOTE needs PD=1, DP=1, P_TP=1 and D_TP=1" >&2
    exit 1
  fi
  P_SERVERS=$NUM_GPUS D_SERVERS=$NUM_GPUS
  PORT_OFFSET=$NUM_GPUS
  add_servers "$P_SERVERS" 1 prefill
  next_gpu=0
  add_servers "$D_SERVERS" 1 decode "$PD_REMOTE"
  NUM_SERVERS=${#SRV_PORT[@]}
  FRONT_PORTS=($(seq "$BASE_PORT" $((BASE_PORT + NUM_GPUS - 1))))
  # This node's address on the route to PD_REMOTE: the decode servers fetch
  # KV metadata from the prefill servers' NIXL side channel there.
  LOCAL_ADDR=$(ip route get "$PD_REMOTE" | sed -n 's/.* src \([^ ]*\).*/\1/p')
elif [[ "$PD" == 1 ]]; then
  D_SERVERS=$(( (NUM_GPUS - P_SERVERS * P_TP) / D_TP ))
  if (( DP != 1 || P_SERVERS < 1 || D_SERVERS < 1 || P_SERVERS * P_TP + D_SERVERS * D_TP != NUM_GPUS )); then
    echo "PD=1 needs DP=1 and P_SERVERS*P_TP + a multiple of D_TP = NUM_GPUS=$NUM_GPUS" >&2
    exit 1
  fi
  add_servers "$P_SERVERS" "$P_TP" prefill
  add_servers "$D_SERVERS" "$D_TP" decode
  NUM_SERVERS=${#SRV_PORT[@]}
  FRONT_PORTS=("$BASE_PORT")
else
  add_servers "$NUM_SERVERS" "$TP" ""
  FRONT_PORTS=("${SRV_PORT[@]}")
fi
NUM_FRONTS=${#FRONT_PORTS[@]}

TS=$(date +%Y%m%d_%H%M%S)
CONCURRENCY=${CONCURRENCY:-}                                  # empty = Offline
N_SAMPLES=${N_SAMPLES:-6396}                                  # requests per fixed-concurrency point
if [[ -n "$CONCURRENCY" ]]; then
  RUN_TAG=conc${CONCURRENCY}_${NUM_SERVERS}x_tp$TP
else
  RUN_TAG=offline_${NUM_SERVERS}x_tp$TP
fi
[[ "$PD" == 1 ]] && RUN_TAG=${RUN_TAG%%_*}_pd_${P_SERVERS}x_tp${P_TP}_${D_SERVERS}x_tp$D_TP
[[ -n "$PD_REMOTE" ]] && RUN_TAG=${RUN_TAG/_pd_/_pd2n_}
(( DP > 1 )) && RUN_TAG=${RUN_TAG}_dp$DP
[[ "$EP" == 1 ]] && RUN_TAG=${RUN_TAG}_ep
[[ -n "$A2A" ]] && RUN_TAG=${RUN_TAG}_$A2A
[[ "$SPEC" == 1 ]] && RUN_TAG=${RUN_TAG}_eagle3
[[ "$FUSIONS" == 1 ]] && RUN_TAG=${RUN_TAG}_fusions
[[ "$MOE_FUSE" == 1 ]] && RUN_TAG=${RUN_TAG}_moefuse
[[ "$PROFILE" == 1 ]] && RUN_TAG=${RUN_TAG}_profile
RESULT_DIR=$SETUPS/results/$RUN_TAG
[[ "$ACCURACY" == only ]] && RESULT_DIR=${RESULT_DIR}_accuracy
RUN_CONFIG=$LOG_DIR/$(basename "$CONFIG" .yaml)_$TS.yaml        # CONFIG with this machine's paths
mkdir -p "$LOG_DIR" "$MOE_CONFIG_DIR"

if (( TP < 1 || DP < 1 || NUM_GPUS % GPUS_PER_SERVER != 0 )); then
  echo "NUM_GPUS=$NUM_GPUS is not a multiple of TP*DP=$GPUS_PER_SERVER" >&2
  exit 1
fi
if [[ "$ACCURACY" != 0 && -z "${HF_TOKEN:-}" ]]; then
  echo "ACCURACY=1 needs HF_TOKEN (GPQA is a gated Hugging Face dataset)." >&2
  exit 1
fi

log() { echo "[$(date +%H:%M:%S)] $*"; }
# on_host <host> <cmd...>: run cmd on this node (empty host) or on <host> over ssh.
on_host() {
  local host=$1; shift
  if [[ -z "$host" ]]; then "$@"; else ssh -o BatchMode=yes "$host" "$(printf '%q ' "$@")"; fi
}
# RDMA bytes sent by the NIC next to each GPU of GPU_LIST on this node.
rdma_tx_bytes() {
  local g
  for g in "${GPU_LIST[@]}"; do
    ethtool -S "$(ls "/sys/class/infiniband/${RDMA_NICS[$g]}/device/net")" |
      awk '$1 == "tx_vport_rdma_unicast_bytes:" { print $2 }'
  done
}
if [[ -n "$PD_REMOTE" ]]; then
  if ! on_host "$PD_REMOTE" test -f "$MODEL_HOST/config.json" -a -d "$SETUPS/scripts"; then
    echo "$PD_REMOTE: no ssh access, or no $MODEL_HOST / $SETUPS there" >&2
    exit 1
  fi
fi

if [[ ! -f "$MODEL_HOST/config.json" ]]; then
  echo "Checkpoint not found at $MODEL_HOST; run quantize_fp8.sh first (or set MODEL_HOST)." >&2
  exit 1
fi
source "$SETUPS/scripts/mlc_download.sh"
fetch_gptoss_data perf/perf_eval_ref.parquet "$PERF_PARQUET"

spec_args=()
patch_args=()
VLLM_PKG=/usr/local/lib/python3.12/dist-packages/vllm
[[ "$EP_FIX" == 1 ]] && patch_args=(-v "$SETUPS/patches/gpt_oss_v0.31_quark_ep.py":$VLLM_PKG/model_executor/models/gpt_oss.py:ro)
if [[ "$MOE_FUSE" == 1 ]]; then
  for f in experts/triton_moe.py experts/fused_moe_act_quant.py modular_kernel.py; do
    patch_args+=(-v "$SETUPS/patches/moe_fuse/${f#experts/}":$VLLM_PKG/model_executor/layers/fused_moe/$f:ro)
  done
  patch_args+=(-e VLLM_MOE_FUSE_ACT_QUANT=1)
fi
if [[ "$SPEC" == 1 ]]; then
  if [[ ! -f "$DRAFTER_HOST/model.safetensors" ]]; then
    log "Downloading $DRAFTER_REPO@${DRAFTER_REVISION:0:8} to $DRAFTER_HOST"
    mkdir -p "$DRAFTER_HOST"
    for f in config.json hf_quant_config.json model.safetensors LICENSE.pdf README.md; do
      wget -q --show-progress -c -O "$DRAFTER_HOST/$f" \
        "https://huggingface.co/$DRAFTER_REPO/resolve/$DRAFTER_REVISION/$f"
    done
  fi
  spec_args=(-v "$DRAFTER_HOST":/drafter:ro)
  spec_cfg="{\"method\": \"eagle3\", \"model\": \"/drafter\", \"num_speculative_tokens\": $NUM_SPEC_TOKENS}"
fi
if [[ "$PROFILE" == 1 ]]; then
  rm -rf "$RESULT_DIR/profile"   # a previous run's tables would end profiling at once
  profile_cfg="{\"profiler\": \"torch\", \"torch_profiler_dir\": \"/profile\", \"ignore_frontend\": true, \"torch_profiler_with_stack\": false, \"max_iterations\": $PROFILE_ITERS}"
fi
if [[ "$FUSIONS" == 1 ]]; then
  compile_cfg='{"use_inductor_graph_partition": true, "pass_config": {"fuse_rope_kvcache": true, "fuse_rope_kvcache_cat_mla": true, "enable_sp": true, "fuse_gemm_comms": true, "fuse_act_padding": true}}'
fi

sed -e "s|^\( *tokenizer_name:\).*|\1 \"$MODEL_HOST\"|" \
    -e "s|^\( *path:\).*perf_eval_ref.parquet.*|\1 \"$PERF_PARQUET\"|" \
    -e "s|^report_dir:.*|report_dir: \"$RESULT_DIR/\"|" "$CONFIG" > "$RUN_CONFIG"
# Client endpoints. Every open connection to one address:port needs its own
# local port, and Linux has only ~28k (ip_local_port_range), fewer than the
# 38k requests an Offline run keeps open at once. So with fewer servers than
# GPUs, each server is listed under several loopback addresses (127.0.0.1,
# 127.0.0.2, ...), each with its own local-port pool. Client workers are
# pinned round-robin to the endpoints, so num_workers must be a multiple of
# the endpoint count.
ADDRS_PER_SERVER=$(( NUM_FRONTS >= NUM_GPUS ? 1 : NUM_GPUS / NUM_FRONTS ))
endpoint_lines=$(for port in "${FRONT_PORTS[@]}"; do for ((k = 1; k <= ADDRS_PER_SERVER; k++)); do
  printf '    - "http://127.0.0.%d:%d"\\n' $k "$port"; done; done)
sed -i -e '/^ *- "http:\/\/\(localhost\|127\.0\.0\.[0-9]*\):[0-9]*"/d' \
       -e "s|^  endpoints:\$|  endpoints:\n${endpoint_lines%\\n}|" "$RUN_CONFIG"
n_endpoints=$((NUM_FRONTS * ADDRS_PER_SERVER))
n_workers=$(sed -n 's/^ *num_workers: *\([0-9]*\).*/\1/p' "$RUN_CONFIG")
if (( n_workers % n_endpoints != 0 )); then
  echo "num_workers=$n_workers in $CONFIG is not a multiple of $n_endpoints endpoints" >&2
  exit 1
fi
if [[ -n "$CONCURRENCY" ]]; then
  sed -i -e "s|^type: \"offline\"|type: \"online\"|" \
         -e "s|^\(name: \"[^\"]*\)offline|\1conc$CONCURRENCY|" \
         -e "s|^\( *n_samples_to_issue:\).*|\1 $N_SAMPLES|" \
         -e "s|^settings:|settings:\n  load_pattern:\n    type: \"concurrency\"\n    target_concurrency: $CONCURRENCY|" \
         "$RUN_CONFIG"
fi
if [[ "$ACCURACY" == only ]]; then
  # The client's accuracy-only mode sends one request at a time, so keep
  # `--mode both` but shrink the perf phase to one request per server.
  sed -i -e "s|^\( *n_samples_to_issue:\).*|\1 $NUM_FRONTS|" "$RUN_CONFIG"
fi

containers() {  # containers [<host>]: the servers' containers on that host
  for ((i = 0; i < NUM_SERVERS; i++)); do
    if [[ "${SRV_HOST[$i]}" == "${1:-}" ]]; then echo "$CONTAINER_PREFIX$i"; fi
  done
}
HOSTS=("" ${PD_REMOTE:+"$PD_REMOTE"})

# On exit (success or failure): save each server's logs, then remove the containers.
cleanup() {
  for ((i = 0; i < NUM_SERVERS; i++)); do
    c=$CONTAINER_PREFIX$i
    on_host "${SRV_HOST[$i]}" docker logs "$c" > "$LOG_DIR/vllm_server_${RUN_TAG}_${TS}_$c.log" 2>&1 || true
    # The server runs as root; hand its profile files back to the user.
    [[ "$PROFILE" == 1 ]] && { docker exec "$c" chown -R "$(id -u):$(id -g)" /profile > /dev/null 2>&1 || true; }
  done
  [[ "$PD" == 1 ]] && { docker logs "$PROXY_CONTAINER" > "$LOG_DIR/pd_proxy_${RUN_TAG}_$TS.log" 2>&1 || true; }
  if [[ "$KEEP_SERVER" != 1 ]]; then
    log "Removing containers ${CONTAINER_PREFIX}0..$((NUM_SERVERS - 1))"
    docker rm -f $(containers) "$PROXY_CONTAINER" > /dev/null 2>&1 || true
    [[ -n "$PD_REMOTE" ]] && { on_host "$PD_REMOTE" docker rm -f $(containers "$PD_REMOTE") > /dev/null 2>&1 || true; }
  fi
  docker rm -f "$LCB_CONTAINER" > /dev/null 2>&1 || true
}

# Remove leftover containers from a previous run (which may have used another
# TP size), and an older single-server container (gpt-oss-vllm), which also
# uses port 8000 and all GPUs.
for host in "${HOSTS[@]}"; do
  existing=$(on_host "$host" docker ps -a --format '{{.Names}}')
  for c in $(for ((i = 0; i < 2 * NUM_GPUS; i++)); do echo "$CONTAINER_PREFIX$i"; done) gpt-oss-vllm "$LCB_CONTAINER" "$PROXY_CONTAINER"; do
    if grep -qx "$c" <<< "$existing"; then
      log "Removing existing container $c${host:+ on $host}"
      on_host "$host" docker rm -f "$c" > /dev/null
    fi
  done
done

# ---------------------------------------------------------------------------
# 1. Prepare the benchmark client and check the config before starting servers.
# ---------------------------------------------------------------------------
if [[ ! -d "$ENDPOINTS_DIR" ]]; then
  log "Cloning mlcommons/endpoints ($ENDPOINTS_COMMIT) to $ENDPOINTS_DIR"
  git clone https://github.com/mlcommons/endpoints.git "$ENDPOINTS_DIR"
  git -C "$ENDPOINTS_DIR" checkout -q "$ENDPOINTS_COMMIT"
fi
# Refuse to run a client that is not exactly ENDPOINTS_COMMIT with no local edits.
if [[ "$(git -C "$ENDPOINTS_DIR" rev-parse HEAD)" != "$(git -C "$ENDPOINTS_DIR" rev-parse "$ENDPOINTS_COMMIT^{commit}")" ]] ||
   ! git -C "$ENDPOINTS_DIR" diff --quiet HEAD; then
  echo "$ENDPOINTS_DIR is not an unmodified checkout of $ENDPOINTS_COMMIT:" >&2
  git -C "$ENDPOINTS_DIR" status --short >&2
  exit 1
fi
log "Syncing endpoints env"
cd "$ENDPOINTS_DIR"
uv sync --frozen

log "Validating $RUN_CONFIG"
uv run inference-endpoint validate-yaml -c "$RUN_CONFIG"

if [[ "$ACCURACY" != 0 ]]; then
  if ! docker image inspect "$LCB_IMAGE" > /dev/null 2>&1; then
    # The upstream dockerfile builds on Docker Hardened Images (dhi.io), which
    # need a Docker Hub login. Build on the public python:3.11 Debian 13 image
    # instead (same Python and Debian versions), as the non-root user the
    # hardened image uses.
    log "Building $LCB_IMAGE (LiveCodeBench scoring service)"
    lcb_src=$ENDPOINTS_DIR/src/inference_endpoint/evaluation/livecodebench
    lcb_dockerfile=$LOG_DIR/lcb_serve_$TS.dockerfile
    sed -e 's|^FROM dhi.io/python:3.11-debian13-sfw-dev |FROM python:3.11-slim-trixie |' \
        -e 's|^FROM dhi.io/python:3.11-debian13 |FROM python:3.11-slim-trixie |' \
        -e 's|^RUN sfw pip install|RUN pip install|' \
        -e 's|^CMD \[|USER 65532:65532\nCMD [|' \
        "$lcb_src/lcb_serve.dockerfile" > "$lcb_dockerfile"
    if grep -q 'dhi.io\|sfw ' "$lcb_dockerfile"; then
      echo "Unexpected $lcb_src/lcb_serve.dockerfile; update the sed above." >&2
      exit 1
    fi
    DOCKER_BUILDKIT=1 docker build -f "$lcb_dockerfile" \
      --secret id=HF_TOKEN,env=HF_TOKEN -t "$LCB_IMAGE" "$lcb_src"
  fi
fi

# Fail early if another process already serves on our ports or uses our GPUs
# (e.g. another user's job on a shared node): the readiness check below would
# otherwise talk to that server.
for host in "${HOSTS[@]}"; do
  host_ports=$(for ((i = 0; i < NUM_SERVERS; i++)); do
                 if [[ "${SRV_HOST[$i]}" == "$host" ]]; then echo "${SRV_PORT[$i]}"; fi
               done
               if [[ -z "$host" ]]; then printf '%s\n' "${FRONT_PORTS[@]}"; fi)
  listening=$(on_host "$host" ss -ltnH)
  busy_ports=$(for port in $(sort -un <<< "$host_ports"); do
    if awk '{ print $4 }' <<< "$listening" | grep -q ":$port\$"; then echo "$port"; fi
  done)
  if [[ -n "$busy_ports" ]]; then
    echo "Port(s) $(echo $busy_ports) already in use by another process${host:+ on $host}:" >&2
    on_host "$host" ss -ltnp 2>/dev/null | grep -E ":($(echo $busy_ports | tr ' ' '|')) " >&2 || true
    exit 1
  fi
  if on_host "$host" bash -c 'command -v rocm-smi' > /dev/null; then
    busy_gpus=$(on_host "$host" rocm-smi --showmemuse --csv 2>/dev/null |
      awk -F, -v ids=",$GPU_IDS," 'NR > 1 && $1 ~ /card/ { g = substr($1, 5) + 0; if (index(ids, "," g ",") && $2 + 0 > 5) print g }' || true)
    if [[ -n "$busy_gpus" ]]; then
      echo "GPU(s) $(echo $busy_gpus)${host:+ on $host} already have >5% VRAM in use; wait until they are free:" >&2
      on_host "$host" rocm-smi --showmemuse >&2 || true
      exit 1
    fi
  fi
done

trap cleanup EXIT

# LiveCodeBench scoring service, with the hardened run command from the
# endpoints LiveCodeBench README. The scorer connects to localhost:13835.
if [[ "$ACCURACY" != 0 ]]; then
  log "Starting $LCB_CONTAINER"
  docker run -d --name "$LCB_CONTAINER" \
    --read-only --tmpfs /tmp:rw,noexec,nosuid,size=1g \
    -p 127.0.0.1:13835:13835 \
    --security-opt=no-new-privileges:true \
    --memory=32g --memory-swap=32g --cpus=24 -e LCB_N_WORKERS=16 \
    --pids-limit=4096 --cap-drop=ALL \
    "$LCB_IMAGE" > /dev/null
fi

# ---------------------------------------------------------------------------
# 2. Launch NUM_SERVERS vLLM servers with TP GPUs each. With --network host the
#    containers share the host's ports, so each gets its own VLLM_PORT range for
#    vLLM's internal ports (torch.distributed etc.); otherwise servers starting
#    together can pick the same random port and fail with EADDRINUSE.
#    HIP_VISIBLE_DEVICES
#    restricts each container to its GPUs; when they all sit on one NUMA node,
#    --cpuset-cpus/--cpuset-mems bind the container to it (a TP8 server spans
#    both nodes and is left unbound).
# ---------------------------------------------------------------------------
for ((i = 0; i < NUM_SERVERS; i++)); do
  port=${SRV_PORT[$i]}
  gpus=${SRV_GPUS[$i]}
  nodes=$(for g in ${gpus//,/ }; do echo "${GPU_NUMA_NODE[$g]}"; done | sort -u)
  numa_args=()
  if [[ $(wc -l <<< "$nodes") == 1 ]]; then
    numa_args=(--cpuset-cpus "${NUMA_CPUS[$nodes]}" --cpuset-mems "$nodes")
  fi
  # PD=1: NixlConnector on every server, each with its own NIXL handshake port.
  pd_args=()
  if [[ "$PROFILE" == 1 ]]; then
    mkdir -p "$RESULT_DIR/profile/${CONTAINER_PREFIX}$i"
    pd_args+=(-v "$RESULT_DIR/profile/${CONTAINER_PREFIX}$i":/profile)
  fi
  if [[ -n "$PD_REMOTE" ]]; then
    # PD_REMOTE: side channel on the node's routable address; RDMA on the GPU's NIC.
    pd_args+=(-e VLLM_NIXL_SIDE_CHANNEL_HOST="${SRV_HOST[$i]:-$LOCAL_ADDR}"
              --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1
              -e UCX_TLS="$UCX_TLS_PD" -e UCX_NET_DEVICES="${RDMA_NICS[$gpus]}:1")
  elif [[ -n "${SRV_ROLE[$i]}" ]]; then
    pd_args+=(-e VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1)
  fi
  [[ -n "${SRV_ROLE[$i]}" ]] && pd_args+=(-e VLLM_NIXL_SIDE_CHANNEL_PORT=$((5600 + 50 * i)))
  log "Launching ${CONTAINER_PREFIX}$i${SRV_ROLE[$i]:+ (${SRV_ROLE[$i]})}${SRV_HOST[$i]:+ on ${SRV_HOST[$i]}} on GPU(s) $gpus (NUMA $(echo $nodes)), TP${SRV_TP[$i]} DP$DP, port $port${PD_REMOTE:+, NIC ${RDMA_NICS[$gpus]}}"
  on_host "${SRV_HOST[$i]}" docker run -d --name "${CONTAINER_PREFIX}$i" \
    --network host --ipc host \
    --device /dev/kfd --device /dev/dri --group-add video \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --shm-size 64g \
    "${numa_args[@]}" \
    -e HIP_VISIBLE_DEVICES="$gpus" \
    -e VLLM_PORT=$((40000 + 100 * i)) \
    -e VLLM_USE_V1=1 \
    -e VLLM_LOGGING_LEVEL=INFO \
    -e VLLM_ROCM_USE_AITER=1 \
    -e VLLM_ROCM_USE_AITER_MOE=0 \
    -e VLLM_USE_TRITON_FLASH_ATTN=0 \
    -e VLLM_ENGINE_ITERATION_TIMEOUT_S=36000 \
    -e HIP_FORCE_DEV_KERNARG=1 \
    -e USE_FASTSAFETENSOR=1 \
    -e SAFETENSORS_FAST_GPU=1 \
    -v "$MODEL_HOST":"$MODEL" \
    -v "$MOE_CONFIG_DIR":/moe_configs:ro \
    "${spec_args[@]}" \
    "${patch_args[@]}" \
    "${pd_args[@]}" \
    -e VLLM_TUNED_CONFIG_FOLDER=/moe_configs \
    "$IMAGE" \
    --model "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --tensor-parallel-size "${SRV_TP[$i]}" \
    --data-parallel-size "$DP" \
    $([[ "$EP" == 1 ]] && echo --enable-expert-parallel) \
    ${A2A:+--all2all-backend "$A2A"} \
    --quantization quark \
    --dtype bfloat16 \
    --kv-cache-dtype fp8 \
    --max-model-len 36864 \
    --gpu-memory-utilization 0.95 \
    --max-num-batched-tokens 65536 \
    --max-num-seqs 1792 \
    --enable-chunked-prefill \
    --block-size 64 \
    --no-enable-prefix-caching \
    --async-scheduling \
    $([[ "$LOG_STATS" == 1 ]] || echo --disable-log-stats) \
    ${spec_cfg:+--speculative-config "$spec_cfg"} \
    ${compile_cfg:+--compilation-config "$compile_cfg"} \
    ${profile_cfg:+--profiler-config "$profile_cfg"} \
    ${SRV_ROLE[$i]:+--kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_both"}'} \
    --port "$port" > /dev/null
done

# ---------------------------------------------------------------------------
# 3. Wait until all servers answer. Fail early if any container dies or
#    startup exceeds READY_TIMEOUT_S.
# ---------------------------------------------------------------------------
log "Waiting for $NUM_SERVERS servers (timeout ${READY_TIMEOUT_S}s)"
start=$SECONDS
for ((i = 0; i < NUM_SERVERS; i++)); do
  c=${CONTAINER_PREFIX}$i
  host=${SRV_HOST[$i]}
  port=${SRV_PORT[$i]}
  until curl -sf "${host:-localhost}:$port/v1/models" | grep -q "\"$SERVED_NAME\""; do
    if [[ "$(on_host "$host" docker inspect -f '{{.State.Running}}' "$c" 2>/dev/null)" != true ]]; then
      log "$c exited during startup; last logs:"
      on_host "$host" docker logs --tail 50 "$c" || true
      exit 1
    fi
    if (( SECONDS - start > READY_TIMEOUT_S )); then
      log "$c not ready after ${READY_TIMEOUT_S}s; last logs:"
      on_host "$host" docker logs --tail 50 "$c" || true
      exit 1
    fi
    sleep 10
  done
  log "$c ready on ${host:+$host}:$port after $((SECONDS - start))s"
done

# PD_REMOTE: one proxy per prefill/decode pair i, on BASE_PORT + i, all in one
# container (it exits as soon as any of them dies).
if [[ -n "$PD_REMOTE" ]]; then
  proxy_cmd=
  for ((i = 0; i < NUM_GPUS; i++)); do
    proxy_cmd+="python3 /pd_proxy.py --port ${FRONT_PORTS[$i]} --prefill http://127.0.0.1:${SRV_PORT[$i]}"
    proxy_cmd+=" --decode http://$PD_REMOTE:${SRV_PORT[$((NUM_GPUS + i))]} & "
  done
  log "Starting $PROXY_CONTAINER: $NUM_GPUS proxies on :${FRONT_PORTS[0]}-${FRONT_PORTS[-1]} (prefill here, decode on $PD_REMOTE)"
  docker run -d --name "$PROXY_CONTAINER" --network host \
    -v "$SETUPS/scripts/pd_proxy.py":/pd_proxy.py:ro --entrypoint bash "$IMAGE" \
    -c "${proxy_cmd}wait -n" > /dev/null
  for port in "${FRONT_PORTS[@]}"; do
    until curl -sf "localhost:$port/v1/models" | grep -q "\"$SERVED_NAME\""; do
      if [[ "$(docker inspect -f '{{.State.Running}}' "$PROXY_CONTAINER" 2>/dev/null)" != true ]]; then
        log "$PROXY_CONTAINER exited; last logs:"
        docker logs --tail 50 "$PROXY_CONTAINER" || true
        exit 1
      fi
      sleep 1
    done
  done
# PD=1: start the P/D proxy (in the vLLM image, which has aiohttp) in front.
elif [[ "$PD" == 1 ]]; then
  p_urls=() d_urls=()
  for ((i = 0; i < NUM_SERVERS; i++)); do
    if [[ "${SRV_ROLE[$i]}" == prefill ]]; then p_urls+=("http://127.0.0.1:${SRV_PORT[$i]}")
    else d_urls+=("http://127.0.0.1:${SRV_PORT[$i]}"); fi
  done
  log "Starting $PROXY_CONTAINER on :$BASE_PORT (prefill ${p_urls[*]##*:}, decode ${d_urls[*]##*:})"
  docker run -d --name "$PROXY_CONTAINER" --network host \
    -v "$SETUPS/scripts/pd_proxy.py":/pd_proxy.py:ro --entrypoint python3 "$IMAGE" \
    /pd_proxy.py --port "$BASE_PORT" --prefill "${p_urls[@]}" --decode "${d_urls[@]}" > /dev/null
  until curl -sf "localhost:$BASE_PORT/v1/models" | grep -q "\"$SERVED_NAME\""; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$PROXY_CONTAINER" 2>/dev/null)" != true ]]; then
      log "$PROXY_CONTAINER exited; last logs:"
      docker logs --tail 50 "$PROXY_CONTAINER" || true
      exit 1
    fi
    sleep 1
  done
fi

# Record how every server was launched (docker inspect: vLLM arguments, environment, GPUs,
# CPU binding, mounts) and this script's options. It is copied into the run folder as
# server_configs/servers.json once the benchmark finishes; scripts/write_disclosures.py
# reads it to describe the point's parallelism and engine settings (rules §8.1, §8.2).
SERVERS_JSON=$LOG_DIR/servers_${RUN_TAG}_$TS.json
server_specs=()
for ((i = 0; i < NUM_SERVERS; i++)); do server_specs+=("${SRV_HOST[$i]:+${SRV_HOST[$i]}:}$CONTAINER_PREFIX$i"); done
python3 "$SETUPS/scripts/record_servers.py" "$SERVERS_JSON" "$IMAGE" \
  TP="$TP" DP="$DP" EP="$EP" A2A="$A2A" SPEC="$SPEC" NUM_SPEC_TOKENS="$NUM_SPEC_TOKENS" FUSIONS="$FUSIONS" \
  MOE_FUSE="$MOE_FUSE" EP_FIX="$EP_FIX" PD="$PD" P_SERVERS="$P_SERVERS" P_TP="$P_TP" D_TP="$D_TP" \
  PD_REMOTE="$PD_REMOTE" PROFILE="$PROFILE" GPU_IDS="$GPU_IDS" CONCURRENCY="$CONCURRENCY" \
  N_SAMPLES="$N_SAMPLES" ACCURACY="$ACCURACY" -- "${server_specs[@]}" ||
  { log "WARNING: could not record the server configs (server_configs/servers.json)"; SERVERS_JSON=; }

# ---------------------------------------------------------------------------
# 4. Smoke test every endpoint.
# ---------------------------------------------------------------------------
[[ -n "$PD_REMOTE" ]] && tx_before=($(rdma_tx_bytes))
for port in "${FRONT_PORTS[@]}"; do
  log "Probing :$port"
  uv run inference-endpoint probe --endpoints "http://localhost:$port" --model "$SERVED_NAME"
done
# PD_REMOTE: each probe's KV cache must have left its prefill GPU's NIC by RDMA.
if [[ -n "$PD_REMOTE" ]]; then
  tx_after=($(rdma_tx_bytes))
  for ((k = 0; k < NUM_GPUS; k++)); do
    sent=$((tx_after[k] - tx_before[k]))
    log "Pair $k: ${RDMA_NICS[${GPU_LIST[$k]}]} sent $((sent / 1024)) KiB by RDMA"
    if (( sent < 1024 * 1024 )); then
      echo "Pair $k sent under 1 MiB by RDMA: its KV cache did not go over ${RDMA_NICS[${GPU_LIST[$k]}]} (see the decode server's log)" >&2
      exit 1
    fi
  done
fi

# ---------------------------------------------------------------------------
# 5. Run the Offline benchmark (no warmup: it would reuse perf-dataset prompts,
#    which Endpoints v1.0 §6.3.1 only allows with salting). Client workers
#    are pinned round-robin to the endpoints (num_workers must be a multiple
#    of NUM_SERVERS), so load is split evenly.
# ---------------------------------------------------------------------------
BENCH_LOG=$LOG_DIR/gpt_oss_120b_${RUN_TAG}_$TS.log
log "Running benchmark ($RUN_TAG, mode $MODE)"
if [[ "$PROFILE" != 1 ]]; then
  uv run inference-endpoint benchmark from-config -c "$RUN_CONFIG" --mode "$MODE" 2>&1 | tee "$BENCH_LOG"
  if [[ -n "$SERVERS_JSON" ]]; then
    mkdir -p "$RESULT_DIR/server_configs"
    cp "$SERVERS_JSON" "$RESULT_DIR/server_configs/servers.json"
  fi
else
  # PROFILE=1: run the client in its own process group, start the profilers
  # PROFILE_START_S into the run, wait until every rank has written its kernel
  # table (written after its trace), then stop the client like Ctrl+C would.
  setsid uv run inference-endpoint benchmark from-config -c "$RUN_CONFIG" --mode "$MODE" \
    > >(tee "$BENCH_LOG") 2>&1 &
  bench=$!
  n_ranks=0
  for tp in "${SRV_TP[@]}"; do n_ranks=$((n_ranks + tp)); done
  start=$SECONDS
  while kill -0 "$bench" 2> /dev/null && (( SECONDS - start < PROFILE_START_S )); do sleep 5; done
  if kill -0 "$bench" 2> /dev/null; then
    log "Profiling $PROFILE_ITERS steps on every server"
    curls=()
    for port in "${SRV_PORT[@]}"; do curl -sf -X POST "localhost:$port/start_profile" > /dev/null & curls+=($!); done
    wait "${curls[@]}" || true
    while kill -0 "$bench" 2> /dev/null &&
          (( $(find "$RESULT_DIR/profile" -name 'profiler_out_*.txt' | wc -l) < n_ranks )); do
      sleep 5
    done
    log "Profiles written for $n_ranks ranks; stopping the benchmark"
    kill -INT -- -"$bench" 2> /dev/null || true
    for _ in $(seq 60); do kill -0 "$bench" 2> /dev/null || break; sleep 1; done
    kill -KILL -- -"$bench" 2> /dev/null || true
  fi
  wait "$bench" || true
  log "Profiles: $RESULT_DIR/profile/<container>/ (profiler_out_<rank>.txt, *.pt.trace.json.gz)"
  for f in $(find "$RESULT_DIR/profile" -name 'profiler_out_0.txt' | sort); do
    echo "===== $f (top kernels by GPU time)"
    head -30 "$f"
  done
  exit 0
fi

# ---------------------------------------------------------------------------
# 6. Print the full report and the key metrics (result_summary.json latencies are in ns).
# ---------------------------------------------------------------------------
if [[ "$ACCURACY" != only ]]; then
log "Report: $RESULT_DIR/report.txt"
cat "$RESULT_DIR/report.txt"
python3 - "$RESULT_DIR/performance/result_summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("\n========== Key metrics ==========")
print(f"System throughput : {d['tps']:.2f} tokens/s")
inter = d.get("e2e_avg_interactivity")
print(f"Interactivity     : {inter:.2f} tokens/s per user" if inter is not None else "Interactivity     : n/a")
# TTFT/TPOT are only recorded with streaming on.
p90_ttft = ((d.get("ttft") or {}).get("percentiles") or {}).get("90.0")
med_tpot = (d.get("tpot") or {}).get("median")
print(f"P90 TTFT          : {p90_ttft / 1e6:.2f} ms" if p90_ttft else "P90 TTFT          : n/a (streaming off)")
print(f"Median TPOT       : {med_tpot / 1e6:.2f} ms" if med_tpot else "Median TPOT       : n/a (streaming off)")
PY
fi

# ---------------------------------------------------------------------------
# 7. (ACCURACY=1) Accuracy scores. The client downloads AIME25 / GPQA /
#    LiveCodeBench from Hugging Face into $ENDPOINTS_DIR/dataset_cache on first use.
# ---------------------------------------------------------------------------
if [[ "$ACCURACY" == 1 || "$ACCURACY" == only ]]; then
  python3 - "$RESULT_DIR/accuracy/accuracy_results.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("\n========== Accuracy ==========")
for e in d["accuracy_scores"]:
    print(f"{e['dataset_name']:24s}: {e['score']} ({e.get('num_repeats')} repeats)")
print(f"{'Average (sample-weighted)':24s}: {d.get('average_accuracy')}")
PY
fi
