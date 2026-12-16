#!/bin/bash
# etcd + NATS for one job, inside the Dynamo 1.4.2 runtime image (etcd in /usr/local/bin/etcd/).
# Usage: launch-infra.sh <output dir>
set -euo pipefail
out=$1
export PATH="/opt/dynamo/venv/bin:/usr/local/bin/etcd:${PATH}"
control_ip=$(hostname -I | awk '{print $1}')
printf '%s\n' "$control_ip" > "${DYNAMO_CONTROL_IP_FILE}"
etcd --name "endpoints-${SLURM_JOB_ID}" \
  --data-dir "/tmp/endpoints-etcd-${SLURM_JOB_ID}" \
  --listen-client-urls "http://0.0.0.0:2379" --advertise-client-urls "http://${control_ip}:2379" \
  --listen-peer-urls "http://127.0.0.1:2380" --initial-advertise-peer-urls "http://127.0.0.1:2380" \
  --initial-cluster "endpoints-${SLURM_JOB_ID}=http://127.0.0.1:2380" \
  >"${out}/etcd.log" 2>&1 &
etcd_pid=$!
nats-server --addr 0.0.0.0 --port 4222 --http_port 8222 >"${out}/nats.log" 2>&1 &
nats_pid=$!
trap 'kill "$etcd_pid" "$nats_pid" 2>/dev/null || true; wait 2>/dev/null || true' EXIT
for attempt in $(seq 1 60); do
  if curl --fail --silent --max-time 3 http://127.0.0.1:2379/health >/dev/null && \
     curl --fail --silent --max-time 3 http://127.0.0.1:8222/healthz >/dev/null; then
    echo "DYNAMO_INFRASTRUCTURE_READY control_ip=${control_ip}"
    wait -n "$etcd_pid" "$nats_pid"
    exit 1
  fi
  kill -0 "$etcd_pid" "$nats_pid"
  sleep 2
done
echo "Dynamo infrastructure readiness timed out" >&2
exit 1
