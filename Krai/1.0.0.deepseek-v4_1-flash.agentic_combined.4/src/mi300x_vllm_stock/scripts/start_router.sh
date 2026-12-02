#!/usr/bin/env bash
# Start (or replace) the router in front of the replicas NAME-r0..r(N-1) on :PORT+101..+N
# (REPLICAS=N, default 2).
#
#   ./start_router.sh NAME PORT                  # nginx: split by hash of X-Session-ID (2 replicas only)
#   ROUTER=haproxy ./start_router.sh NAME PORT   # HAProxy: a new session goes to the replica
#                                                # with fewer requests in flight, and stays there
#
# Both keep every turn of a conversation on one replica, so the prefix cache holds.
set -euo pipefail
NAME=$1; PORT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
LOG_DIR=${LOG_DIR:-$HERE/logs}
N=${REPLICAS:-2}; R0=$((PORT + 101)); R1=$((PORT + 102))
docker rm -f "${NAME}-router" >/dev/null 2>&1 || true
case "${ROUTER:-nginx}" in
  nginx)
    [ "$N" -eq 2 ] || { echo "the nginx config serves two replicas; use ROUTER=haproxy for $N" >&2; exit 2; }
    CONF="$LOG_DIR/nginx_dp2_router_${NAME}.conf"
    sed -e "s|@ROUTER_PORT@|$PORT|" -e "s|@R0_PORT@|$R0|" -e "s|@R1_PORT@|$R1|" "$HERE/nginx_dp2_router.conf" > "$CONF"
    docker run -d --name "${NAME}-router" --network host --ulimit nofile=65536:65536 \
      -v "$CONF:/etc/nginx/nginx.conf:ro" -v "$LOG_DIR:/logs" nginx:1.27.5-alpine >/dev/null ;;
  haproxy)
    CONF="$LOG_DIR/haproxy_router_${NAME}.cfg"
    { sed -e "s|@ROUTER_PORT@|$PORT|" "$HERE/haproxy_router.cfg"
      for ((i = 0; i < N; i++)); do echo "  server r$i 127.0.0.1:$((PORT + 101 + i))"; done; } > "$CONF"
    docker run -d --name "${NAME}-router" --network host --ulimit nofile=65536:65536 \
      -v "$CONF:/usr/local/etc/haproxy/haproxy.cfg:ro" haproxy:3.0.12-alpine >/dev/null ;;
  *) echo "ROUTER must be nginx or haproxy" >&2; exit 2 ;;
esac
echo "router ${NAME}-router (${ROUTER:-nginx}) on :$PORT -> $N replicas from :$R0, config $CONF"
