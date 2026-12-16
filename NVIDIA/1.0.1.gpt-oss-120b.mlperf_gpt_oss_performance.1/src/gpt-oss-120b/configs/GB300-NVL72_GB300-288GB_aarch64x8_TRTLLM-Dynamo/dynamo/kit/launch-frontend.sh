#!/bin/bash
# One Dynamo 1.4.2 frontend (flags: fastokens, router round-robin unless ROUTER_MODE is set, TCP requests, NATS events),
# run in the Dynamo runtime image. Usage: launch-frontend.sh <port> <url file to append to>
# ROUTER_MODE overrides the router (e.g. least-loaded: fewest in-flight requests per worker).
# ENFORCE_DISAGG=0 for aggregated workers (default 1: refuse to route without a prefill worker).
# The frontends of a job share one url file, each appending its own line. DYNAMO_FRONTEND_LOG_DIR holds the runtime log
# (default: beside the url file's directory). DYNAMO_TOKENIZER, DYNAMO_REQUEST_PLANE, DYNAMO_EVENT_PLANE and
# DYNAMO_DISCOVERY are the point's Dynamo settings in gptoss_config.yaml; DYNAMO_FRONTEND_TIMEOUT bounds
# the model registration.
set -euo pipefail
port=$1
url_file=$2
export PATH="/opt/dynamo/venv/bin:/usr/local/bin/etcd:${PATH}"
export PYTHONNOUSERSITE=1
export DYN_LOG='warn,dynamo_llm::model_card=info'
control_ip=$(cat "${DYNAMO_CONTROL_IP_FILE}")
export ETCD_ENDPOINTS="http://${control_ip}:2379"
export NATS_SERVER="nats://${control_ip}:4222"
export DYN_SYSTEM_PORT=$((port + 10000))
export DYN_TCP_RPC_HOST=$(hostname -I | awk '{print $1}')
export DYN_NAMESPACE="${DYN_NAMESPACE:-endpoints-${SLURM_JOB_ID}}"
frontend_log="${DYNAMO_FRONTEND_LOG_DIR:-${url_file%/*}/..}/frontend-$(hostname)-${port}.runtime.log"
echo "FRONTEND_PLACEMENT host=$(hostname) port=${port} cpus=$(taskset -pc $$ 2>/dev/null | awk -F': ' '{print $2}') ns=${DYN_NAMESPACE} router=${ROUTER_MODE:-round-robin}"
python3 -m dynamo.frontend --http-port "$port" \
  --namespace "${DYN_NAMESPACE}" --discovery-backend "${DYNAMO_DISCOVERY:-etcd}" \
  --request-plane "${DYNAMO_REQUEST_PLANE:-tcp}" --event-plane "${DYNAMO_EVENT_PLANE:-nats}" \
  --router-mode "${ROUTER_MODE:-round-robin}" --tokenizer "${DYNAMO_TOKENIZER:-fastokens}" \
  $([ "${ENFORCE_DISAGG:-1}" = 1 ] && echo --enforce-disagg) --no-router-kv-events --no-router-track-active-blocks \
  --no-router-track-output-blocks --no-router-track-prefill-tokens \
  > >(tee "$frontend_log") 2>&1 &
frontend_pid=$!
trap 'kill "$frontend_pid" 2>/dev/null || true; wait "$frontend_pid" 2>/dev/null || true' EXIT
deadline=$((SECONDS + ${DYNAMO_FRONTEND_TIMEOUT:-300}))
until python3 - "$port" "$MODEL_PATH" <<'PY'
import json, sys, urllib.request
try:
    data = json.load(urllib.request.urlopen('http://127.0.0.1:' + sys.argv[1] + '/v1/models', timeout=3))
    assert any(x['id'] == sys.argv[2] for x in data['data'])
except Exception:
    sys.exit(1)
PY
do
  kill -0 "$frontend_pid" || { wait "$frontend_pid"; exit 1; }
  [ "$SECONDS" -lt "$deadline" ] || { echo "Frontend model registration timed out" >&2; exit 1; }
  sleep 5
done
if grep -Fq 'Failed to load fastokens' "$frontend_log"; then
  echo 'Fastokens fallback detected; refuse to benchmark a different frontend' >&2
  exit 1
fi
echo "$(hostname -I | awk '{print $1}'):${port}" >> "$url_file"
echo "DYNAMO_FRONTEND_READY port=${port}"
wait "$frontend_pid"
