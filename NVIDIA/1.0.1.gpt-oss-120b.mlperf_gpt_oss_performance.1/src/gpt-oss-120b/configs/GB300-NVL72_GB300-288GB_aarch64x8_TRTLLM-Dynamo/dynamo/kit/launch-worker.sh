#!/bin/bash
# One Dynamo TRT-LLM worker (all its MPI ranks) in the engine image plus the Dynamo 1.4.2 overlay.
# Usage: launch-worker.sh <agg|prefill|decode> <engine yaml> <status port> [this node's GPU list]
# The caller (the sflow task) has loaded the role's engine environment and exports MODEL_PATH, DYNAMO_KIT,
# DYNAMO_OVERLAY (unset: the engine image already ships Dynamo, no overlay), DYNAMO_CONTROL_IP_FILE and DYNAMO_VERSION.
# TRT-LLM picks device (global rank % visible GPUs), so with the node's GPU list visible each
# rank lands on node_gpus[rank % n]. Without a GPU list the task's CUDA_VISIBLE_DEVICES, else every GPU, is used.
# Site settings (default off, set in the site env file; the measured points set none): DYNAMO_UCX_NET_DEVICES_FMT (e.g. mlx5_{gpu}:1: one InfiniBand
# rail per GPU), NUMA_BIND=1 (pin the worker's process tree to its GPU's NUMA node CPUs, as NUMA-aware Slurm launchers do,
# and turn off TRT-LLM's own leader-thread pinning), DYNAMO_WORKER_CACHE_PREFIX.
# DYNAMO_REQUEST_PLANE, DYNAMO_EVENT_PLANE, DYNAMO_DISCOVERY, DYNAMO_ENDPOINT_TYPES and DYNAMO_WORKER_FLAGS are the
# point's Dynamo settings in gptoss_config.yaml.
set -euo pipefail
role=$1
engine_config=$2
status_port=$3
node_gpus=${4:-${CUDA_VISIBLE_DEVICES:-$(nvidia-smi -L | awk '{printf "%s%d", (NR > 1 ? "," : ""), NR - 1}')}}
export PYTHONNOUSERSITE=1
# The Dynamo overlay (the ai-dynamo and ai-dynamo-runtime 1.4.2 wheels) replaces the inherited PYTHONPATH.
if [ -n "${DYNAMO_OVERLAY:-}" ]; then
  export PYTHONPATH="${DYNAMO_OVERLAY}/python"
fi
# Optional extra environment next to the engine YAML (e.g. VSWA window shares).
arm_env="$(dirname "${engine_config}")/extra-env.yaml"
if [ -f "${arm_env}" ]; then eval "$(python3 "${DYNAMO_KIT}/tools/run_with_env.py" "${arm_env}")"; fi
export CUDA_VISIBLE_DEVICES="${node_gpus}"
IFS=, read -ra gpus <<< "${node_gpus}"
rank=${SLURM_PROCID:-0}
my_gpu=${gpus[$(( rank % ${#gpus[@]} ))]}
if [ -n "${DYNAMO_UCX_NET_DEVICES_FMT:-}" ]; then export UCX_NET_DEVICES="${DYNAMO_UCX_NET_DEVICES_FMT//\{gpu\}/${my_gpu}}"; fi
export DYN_NAMESPACE="${DYN_NAMESPACE:-endpoints-${SLURM_JOB_ID}}"
control_ip=$(cat "${DYNAMO_CONTROL_IP_FILE}")
export ETCD_ENDPOINTS="http://${control_ip}:2379"
export NATS_SERVER="nats://${control_ip}:4222"
export DYN_SYSTEM_PORT="${status_port}"
export DYN_TCP_RPC_HOST=$(hostname -I | awk '{print $1}')
worker_cache="${DYNAMO_WORKER_CACHE_PREFIX:-/tmp/dynamo-worker}-${SLURM_JOB_ID}-${SLURM_STEP_ID:-0}-${rank}"
export HF_MODULES_CACHE="${worker_cache}/hf-modules"
export FLASHINFER_WORKSPACE_BASE="${worker_cache}/flashinfer"
export TORCHINDUCTOR_CACHE_DIR="${worker_cache}/torchinductor"
export TRITON_CACHE_DIR="${worker_cache}/triton"
export CUDA_CACHE_PATH="${worker_cache}/cuda"
mkdir -p "$HF_MODULES_CACHE" "$FLASHINFER_WORKSPACE_BASE" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
bind=()
if [ "${NUMA_BIND:-0}" = 1 ]; then
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "${my_gpu}")
  sysfs=$(printf '%04x:%s' "0x${bus%%:*}" "${bus#*:}" | tr '[:upper:]' '[:lower:]')
  numa_node=$(cat "/sys/bus/pci/devices/${sysfs}/numa_node")
  cpu_list=$(cat "/sys/devices/system/node/node${numa_node}/cpulist")
  [ -n "${cpu_list}" ] || { echo "NUMA_BIND: no CPU list for GPU ${my_gpu} (${sysfs})" >&2; exit 2; }
  export TLLM_NUMA_AWARE_WORKER_AFFINITY=0
  bind=(taskset -c "${cpu_list}")
fi
extra_flags=()
if [ -n "${DYNAMO_WORKER_FLAGS:-}" ]; then read -ra extra_flags <<< "${DYNAMO_WORKER_FLAGS}"; fi
echo "WORKER_PLACEMENT role=${role} host=$(hostname) rank=${rank} gpu=${my_gpu} visible=${CUDA_VISIBLE_DEVICES} ucx_net=${UCX_NET_DEVICES:-unset} ns=${DYN_NAMESPACE} bind=${bind[*]:-none}"
if [ "$rank" = 0 ] && [ -n "${DYNAMO_OVERLAY:-}" ]; then python3 "${DYNAMO_KIT}/tools/runtime-gate.py"; fi
# trtllm-llmapi-launch removes the MPI-prefixed variables (UCX_, OMPI_, SLURM_, ...) before it runs this command, and only for
# it (the MGMN leader, which runs the model, keeps them); pass back the ones the worker needs. The list only adds: every other
# variable, such as a point's role env (NCCL_*), reaches both processes unchanged.
launch_env=(env)
while IFS= read -r item; do launch_env+=("${item}"); done < <(env | grep -E '^(UCX_|OMPI_MCA_|TRTLLM_|TLLM_|HF_|PYTHONPATH=|PYTHONNOUSERSITE=|PYTHONDONTWRITEBYTECODE=|PYTHONPYCACHEPREFIX=|DYN_|ETCD_ENDPOINTS=|NATS_SERVER=|DYNAMO_OVERLAY=|FLASHINFER_WORKSPACE_BASE=|TORCHINDUCTOR_CACHE_DIR=|TRITON_CACHE_DIR=|CUDA_CACHE_PATH=|CUDA_VISIBLE_DEVICES=)' || true)
# Host-memory guard rails (site settings, default off). One measurement lost two of a node's four workers to the host OOM
# killer (exit 137) as their warm-up ended, all four warming up together. DYNAMO_WORKER_STAGGER_S=<s> delays this worker's launch
# by <s> times its GPU index (mod 4) so a node's workers do not warm up in step; DYNAMO_WORKER_MEMWATCH_S=<s> logs a MEMWATCH
# line (node memory, the cgroup, the three largest processes) every <s> seconds, so the next kill names its consumer.
stagger=${DYNAMO_WORKER_STAGGER_S:-0}
if [ "${stagger}" -gt 0 ] 2>/dev/null; then
  delay=$(( stagger * (my_gpu % 4) ))
  echo "WORKER_STAGGER gpu=${my_gpu} delay_s=${delay}"
  sleep "${delay}"
fi
memwatch_pid=
if [ "${DYNAMO_WORKER_MEMWATCH_S:-0}" -gt 0 ] 2>/dev/null; then
  (
    while :; do
      cg=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo na)
      cgmax=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo na)
      mem=$(awk '/^(MemTotal|MemAvailable|Shmem):/ {printf "%s%dMiB ", $1, $2 / 1024}' /proc/meminfo 2>/dev/null || true)
      top=$(ps -eo rss=,comm= --sort=-rss 2>/dev/null | head -3 | awk '{printf "%s:%dMiB,", $2, $1 / 1024}' || true)
      echo "MEMWATCH t=$(date +%T) gpu=${my_gpu} ${mem}cgroup_current=${cg} cgroup_max=${cgmax} top=${top}"
      sleep "${DYNAMO_WORKER_MEMWATCH_S}"
    done
  ) &
  memwatch_pid=$!
fi
${bind[@]+"${bind[@]}"} trtllm-llmapi-launch "${launch_env[@]}" python3 -m dynamo.trtllm \
  --model-path "${MODEL_PATH}" --served-model-name "${MODEL_PATH}" \
  --extra-engine-args "${engine_config}" --disaggregation-mode "${role}" \
  --namespace "${DYN_NAMESPACE}" --discovery-backend "${DYNAMO_DISCOVERY:-etcd}" \
  --request-plane "${DYNAMO_REQUEST_PLANE:-tcp}" --event-plane "${DYNAMO_EVENT_PLANE:-nats}" \
  --endpoint-types "${DYNAMO_ENDPOINT_TYPES:-completions}" ${extra_flags[@]+"${extra_flags[@]}"} &
worker_pid=$!
trap '[ -z "${memwatch_pid}" ] || kill "${memwatch_pid}" 2>/dev/null || true; kill "$worker_pid" 2>/dev/null || true; wait "$worker_pid" 2>/dev/null || true' EXIT
if [ "$rank" = 0 ]; then
  deadline=$((SECONDS + ${DYNAMO_STARTUP_TIMEOUT:-1800}))
  until curl --fail --silent --max-time 5 "http://127.0.0.1:${status_port}/health" >/dev/null; do
    kill -0 "$worker_pid" || { wait "$worker_pid"; exit 1; }
    [ "$SECONDS" -lt "$deadline" ] || { echo "Dynamo worker readiness timed out" >&2; exit 1; }
    sleep 5
  done
  echo "DYNAMO_WORKER_READY role=${role}"
fi
wait "$worker_pid"
