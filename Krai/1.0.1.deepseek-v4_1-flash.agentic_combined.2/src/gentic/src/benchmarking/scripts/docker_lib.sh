#!/bin/bash
# Docker helpers of the MLPerf harness (param_search_multireplica_mlperf.sh sources this file).

# Remove a container and wait until its name is free: `docker rm -f` returns at once while a `--rm` container that
# just stopped is still being removed ("removal already in progress"), and the next run's `docker run --name` with
# the same name then fails with a conflict
function remove_container() {
  local name=$1 t
  docker rm -f "$name" >/dev/null 2>&1 || true
  for t in $(seq 120); do
    docker container inspect "$name" >/dev/null 2>&1 || return 0
    sleep 1
  done
  echo "WARNING: container $name still exists after 120 s" >&2
}

# Remove every container with a label (key=value), each as remove_container does
function remove_labeled() {
  local c
  for c in $(docker ps -aq --filter "label=$1" 2>/dev/null); do
    remove_container "$c"
  done
}
