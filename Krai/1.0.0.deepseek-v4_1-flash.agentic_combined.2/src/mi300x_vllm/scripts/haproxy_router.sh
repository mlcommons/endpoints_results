#!/usr/bin/env bash
# Load-aware sticky session router (Track B1 of docs/c512_layout_test_plan_20261025.md).
# The first request of a conversation (X-Session-ID) goes to the replica with the fewest in-flight requests
# (balance leastconn); every later request of that conversation sticks to the same replica (stick table), so the
# prefix cache stays warm. Replaces nginx split_clients, whose fixed 25 % hash buckets left one 4x TP2 replica at
# 76 running and another at the 192 cap with 89 waiting (full C512, 2026-10-24).
# Requests without the header (health, preflight) are plain leastconn.
# Usage: haproxy_router.sh <port> <container_name> <log_dir> <backend_port>...
set -euo pipefail
PORT="$1"; NAME="$2"; LOGDIR="$3"; shift 3
IMAGE="${HAPROXY_IMAGE:-haproxy:3.0.12-alpine}"
CONF="$LOGDIR/haproxy_router.cfg"
{
  cat <<EOF
global
  maxconn 65536
  log stdout format raw local0
defaults
  mode http
  log global
  option dontlognull
  option http-no-delay
  timeout connect 5s
  timeout client 86400s
  timeout server 86400s
  timeout http-keep-alive 2s
frontend fe
  bind :$PORT
  http-request capture req.hdr(X-Session-ID) len 64
  log-format "%Ts %[capture.req.hdr(0)] %s %ST %Ta"
  default_backend replicas
backend replicas
  balance leastconn
  stick-table type string len 64 size 1m expire 12h
  stick on req.hdr(X-Session-ID)
EOF
  i=0; for p in "$@"; do echo "  server r$i 127.0.0.1:$p"; i=$((i + 1)); done
} > "$CONF"
chmod a+r "$CONF"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --network host --ulimit nofile=1048576:1048576 \
  -v "$CONF:/usr/local/etc/haproxy/haproxy.cfg:ro" "$IMAGE" >/dev/null
