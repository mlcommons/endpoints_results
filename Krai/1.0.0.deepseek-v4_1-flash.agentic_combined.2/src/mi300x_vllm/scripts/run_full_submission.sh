#!/usr/bin/env bash
# FULL-DATASET submission runs for one release, on the image docker/frozen.lock names (no overlays). Runs every point,
# checks each one as it lands, and, when all pass, builds the release tree with scripts/prepare_submission.sh.
#
#   scripts/run_full_submission.sh <release>            e.g. r2.0
#   nohup scripts/run_full_submission.sh r2.0 > /mnt/llm_data/krai/mlperf/sweeps/r2.0/driver.out 2>&1 &
#
# Points (C mode trajectories): 512 both 2452 first (the riskiest point: if it fails, nothing else is spent), then
# 32/40/64 both 613, 128 perf 613, 256/384 perf 1226 (H200 pattern; SWE-bench at the four points regions.py derives
# for C_max 512). About 13 h on 8 GPUs (r1.2 client time per point: 1.0-2.8 h).
#
# Layout: 2x TP4 replicas + router at every point, --max-num-seqs $MNS (default 320). Patch 012 (vllm#63719) removes
# the >205-running stall, so C512 runs uncapped at 256 per replica, as validated by Kasun (C512-debug-20261026-074013: no
# hang at 268 running; C256-20261026-110210 full --mode both). 320 sizes 012's persistent buffers (sampler fp32 logits
# ~1.1 GiB, candidate scores ~0.9 GiB) and never binds (at most 256 per replica).
#   C512_LAYOUT=tp2x4  falls back to the r1.2 C512 layout: 4x TP2 + HAProxy, FULL_DECODE_ONLY, mns 192, gpu-mem 0.95.
#
# Env: POINTS ("512 32 40 64 128 256 384"), MNS (320), C512_LAYOUT (tp4x2|tp2x4), ROUTER (nginx|haproxy, 2x TP4 points),
#      COHORT (2026-12-C0), PREPARE (1: build the tree when every point passes), STOP_ON_FAIL (1),
#      WAIT (0: refuse if the GPUs are busy; 1: poll every 30 min until they are free), DRY_RUN (1: print, run nothing),
#      CLIENT_TIMEOUT (36000 s per point)
# GPUs are shared: start this only with Hasith's go. It never stops anyone else's containers (only vllm-fast*).
set -uo pipefail
REL="${1:?release, e.g. r2.0}"; [[ "$REL" =~ ^r[0-9]+\.[0-9]+$ ]] || { echo "release must look like r2.0" >&2; exit 2; }
REPO="$(cd "$(dirname "$0")/.." && pwd)"; RUNS=/mnt/llm_data/krai/mlperf/runs; OUT=/mnt/llm_data/krai/mlperf/sweeps/$REL
DATASET=/mnt/llm_data/krai/datasets/mlperf_agentic_inference_dataset.jsonl
DATASET_SHA=1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae
POINTS="${POINTS:-512 32 40 64 128 256 384}"; MNS="${MNS:-320}"; C512_LAYOUT="${C512_LAYOUT:-tp4x2}"
COHORT="${COHORT:-2026-12-C0}"; PREPARE="${PREPARE:-1}"; STOP_ON_FAIL="${STOP_ON_FAIL:-1}"; WAIT="${WAIT:-0}"; DRY_RUN="${DRY_RUN:-0}"
CLIENT_TIMEOUT="${CLIENT_TIMEOUT:-36000}"; TEMPLATE="$REPO/templates/bench_config.yaml.template"
mkdir -p "$OUT"; LOG="$OUT/driver.log"
log() { echo "[$(date -u +%FT%TZ)] [$REL] $*" | tee -a "$LOG"; }
cleanup() { for c in $(docker ps -a --format '{{.Names}}' | grep -E '^vllm-fast(-[0-9]+|-router)?$'); do docker rm -f "$c" >/dev/null 2>&1; done; }
is_busy() { docker ps --format '{{.Names}}' | grep -qi kasun && return 0   # someone else's GPU job (ours are cleaned first)
  pgrep -u kasun -f "benchmark from-config" >/dev/null 2>&1 && return 0
  for v in $(rocm-smi --showmemuse 2>/dev/null | grep -a "VRAM%" | awk '{print $NF}'); do [ "${v:-100}" -ge 5 ] && return 0; done; return 1; }
mode_of() { case "$1" in 32|40|64|512) echo both;; *) echo perf;; esac; }
traj_of() { if [ "$1" -ge 512 ]; then echo 2452; elif [ "$1" -ge 256 ]; then echo 1226; else echo 613; fi; }

# ---------------- preflight: everything a full run needs, checked before any GPU time is spent
LOCK="$REPO/docker/frozen.lock"; FROZEN=$(awk '/^tag:/{print $2}' "$LOCK"); LOCK_ID=$(awk '/^image_id:/{print $2}' "$LOCK")
LOCK_REL=$(awk '/^release:/{print $2}' "$LOCK"); ok=1
fail() { log "PREFLIGHT FAIL: $*"; ok=0; }
[ "$LOCK_REL" = "$REL" ] || fail "docker/frozen.lock is release '${LOCK_REL:-none}', not $REL (scripts/build_frozen_image.sh with RELEASE=$REL)"
[ "$(docker image inspect -f '{{.Id}}' "$FROZEN" 2>/dev/null)" = "$LOCK_ID" ] || fail "image $FROZEN missing or its ID differs from the lock"
[ "$(sha256sum "$DATASET" | cut -d' ' -f1)" = "$DATASET_SHA" ] || fail "dataset SHA-256"
for id in $(awk '/^patches:/{print $2}' "$LOCK" | tr ',' ' '); do   # RB-6: every frozen patch has a public PR
  grep -qE '^ *pr: *"?https://github.com/' "$REPO/patches/$id/META.yaml" || fail "patch $id has no public PR in META"; done
for t in templates/system_desc.json templates/point.yaml.template; do grep -qE 'max_supported_concurrency"?: *512\b' "$REPO/$t" || fail "$t: max_supported_concurrency != 512"; done
grep -q "$LOCK_ID" "$REPO/templates/shared_docs/reviewer_notes.md" || log "WARNING: reviewer_notes.md does not quote image ID $LOCK_ID yet; prepare_submission.sh will fail RB-11 until it does"
export SWEBENCH_SERVICE_AUTH_TOKEN="${SWEBENCH_SERVICE_AUTH_TOKEN:-$(cat /home/kasun/dsv41/.swebench_token 2>/dev/null)}"   # never echoed
[ -n "$SWEBENCH_SERVICE_AUTH_TOKEN" ] || fail "no SWE-bench token (env or /home/kasun/dsv41/.swebench_token)"
curl -sf -m 5 http://127.0.0.1:18080/health >/dev/null || fail "SWE-bench service not answering on :18080 (/home/kasun/dsv41/start_swebench_service.sh)"
FREE_GB=$(df -BG --output=avail /mnt/llm_data | tail -1 | tr -dc 0-9); [ "$FREE_GB" -ge 200 ] || fail "only ${FREE_GB} GB free on /mnt/llm_data (need >= 200)"
[ -z "$(git -C "$REPO" status --porcelain -- scripts templates configs docker patches)" ] || log "WARNING: scripts/templates/configs/docker/patches have uncommitted changes; provenance will say -dirty (RB-11: commit before full runs)"
case "$C512_LAYOUT" in tp4x2|tp2x4) ;; *) fail "C512_LAYOUT must be tp4x2 or tp2x4";; esac
[ "$ok" = 1 ] || { log "preflight failed; nothing started"; exit 1; }
log "preflight OK: image $FROZEN ($LOCK_ID), points: $POINTS, mns $MNS, C512 layout $C512_LAYOUT, free ${FREE_GB} GB, cohort $COHORT"

# ---------------- one point
point_cmd() { local C="$1" TAG="$2" mode traj; mode=$(mode_of "$C"); traj=$(traj_of "$C")
  local -a ARGS=(--no-patches --template "$TEMPLATE" --mode "$mode" --trajectories "$traj")
  if [ "$C" -ge 512 ] && [ "$C512_LAYOUT" = tp2x4 ]; then
    ARGS+=(--replicas 4 --server-arg --gpu-memory-utilization --server-arg 0.95 --server-arg --max-num-seqs --server-arg 192
           --server-arg --compilation-config --server-arg '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
           --note "$REL FULL C$C $mode, 4x TP2 + haproxy, FULL_DECODE_ONLY, mns 192, gpu-mem 0.95, $traj trajectories")
    echo "ROUTER=haproxy"
  else
    ARGS+=(--replicas 2 --server-arg --max-num-seqs --server-arg "$MNS" --note "$REL FULL C$C $mode, 2x TP4 + ${ROUTER:-nginx}, mns $MNS, $traj trajectories")
    echo "ROUTER=${ROUTER:-nginx}"
  fi
  printf '%q ' "$REPO/scripts/fast_bench.sh" "$TAG" -c "$C" "${ARGS[@]}"; echo; }
check_point() { local C="$1" D="$2" bad=""   # one line: PASS or FAIL with reasons
  grep -q "^Total samples failed: 0$" "$D/report.txt" 2>/dev/null || bad+=" failed-samples-or-no-report"
  [ "$(awk '/^image:/{print $2}' "$D/server_configs/provenance.txt" 2>/dev/null)" = "$FROZEN" ] || bad+=" image"
  [ "$(grep -m1 -oE 'num_trajectories_to_issue: *[0-9]+' "$D/server_configs/bench_config_resolved.yaml" 2>/dev/null | grep -oE '[0-9]+$')" = "$(traj_of "$C")" ] || bad+=" trajectories"
  if [ "$(mode_of "$C")" = both ]; then [ -s "$D/swe_bench_results.json" ] || bad+=" no-swe-bench-results"; fi
  python3 -c "import json,sys; w=json.load(open('$D/server_configs/warmup_summary.json')); sys.exit(0 if w['requests_issued'] > 0 and w['unrecovered'] == 0 else 1)" 2>/dev/null || bad+=" warmup-log"   # RB-17
  [ -z "$bad" ] && echo PASS || echo "FAIL:$bad"; }

# PREPASSED: run dirs of points that already passed in an earlier invocation (resume after a stop); they count toward the
# seven-point tree like this invocation's passes. e.g. PREPASSED=/mnt/llm_data/krai/mlperf/runs/fast_r20-c512_C512 POINTS="32 40 ..."
TAGP="${REL//./}"; read -r -a DONE <<< "${PREPASSED:-}"; FAILED=()
for C in $POINTS; do
  TAG="$TAGP-c$C"; D="$RUNS/fast_${TAG}_C$C"; read -r ROUTER_ENV < <(point_cmd "$C" "$TAG"); CMD=$(point_cmd "$C" "$TAG" | tail -1)
  if [ "$DRY_RUN" = 1 ]; then echo "C$C: GPUS=0,1,2,3,4,5,6,7 IMAGE=$FROZEN CLIENT_TIMEOUT=$CLIENT_TIMEOUT $ROUTER_ENV $CMD"; continue; fi
  # our previous point's containers release VRAM ~10-15 s after removal: let that settle before calling the GPUs busy
  cleanup; for _ in $(seq 1 18); do is_busy || break; sleep 5; done
  while is_busy; do
    [ "$WAIT" = 1 ] || { log "GPUs busy before C$C (someone else's job); stopping. WAIT=1 polls instead"; cleanup; exit 1; }
    log "GPUs busy before C$C; waiting 30 min"; sleep 1800; done
  [ -e "$D" ] && { mv "$D" "$D.stale-$(date -u +%Y%m%d-%H%M)"; log "moved an earlier $(basename "$D") aside"; }
  cleanup; log "C$C start: $(mode_of "$C"), $(traj_of "$C") trajectories ($ROUTER_ENV)"
  env GPUS=0,1,2,3,4,5,6,7 IMAGE="$FROZEN" CLIENT_TIMEOUT="$CLIENT_TIMEOUT" "$ROUTER_ENV" bash -c "$CMD" >> "$OUT/c$C.out" 2>&1 || log "fast_bench C$C returned non-zero"
  cleanup
  grep -h "client:" "$D/summary.txt" 2>/dev/null | sed "s/^/[$REL] C$C /" | tee -a "$LOG"
  log "C$C hang check: $(python3 -I "$REPO/scripts/hang_verdict.py" "$D" 230 2>&1 | tr '\n' ' ')"
  V=$(check_point "$C" "$D"); log "C$C: $V ($D)"
  if [ "$V" = PASS ]; then DONE+=("$D"); else FAILED+=("C$C"); [ "$STOP_ON_FAIL" = 1 ] && { log "stopping (STOP_ON_FAIL=1); rerun with POINTS=\"<rest>\""; break; }; fi
done
[ "$DRY_RUN" = 1 ] && exit 0
log "runs finished: ${#DONE[@]} passed, failed: ${FAILED[*]:-none}"

# ---------------- release tree: only from a complete, all-pass set (prepare_submission.sh re-checks every rule)
# the shared docs describe the C512 layout in prose (system_desc node_config, reviewer_notes, network_topology); never build a
# tree whose prose describes the other layout
DOCS_TP2=$(grep -c 'four TP2' "$REPO/templates/system_desc.json"); DOCS_OK=1
{ [ "$C512_LAYOUT" = tp2x4 ] && [ "$DOCS_TP2" = 0 ]; } || { [ "$C512_LAYOUT" = tp4x2 ] && [ "$DOCS_TP2" != 0 ]; } && DOCS_OK=0
[ "$DOCS_OK" = 1 ] || log "templates describe C512 as $([ "$DOCS_TP2" = 0 ] && echo 2x TP4 || echo 4x TP2), the runs used $C512_LAYOUT: update templates/system_desc.json and templates/shared_docs/{reviewer_notes,network_topology}.md first"
if [ "${#FAILED[@]}" = 0 ] && [ "$PREPARE" = 1 ] && [ "$DOCS_OK" = 1 ] && [ "${#DONE[@]}" = 7 ]; then
  LAYOUT_NOTE="2x TP4 at every point"; [ "$C512_LAYOUT" = tp2x4 ] && LAYOUT_NOTE="2x TP4 at C32-C384, 4x TP2 + HAProxy at C512"
  NOTE="$REL: frozen image $FROZEN (r1.2 stack + patch 012 vllm#63719 + patch 011); $LAYOUT_NOTE" \
    bash "$REPO/scripts/prepare_submission.sh" "$REL" "$COHORT" "${DONE[@]}" 2>&1 | tee -a "$LOG"
else
  log "tree not built (PREPARE=$PREPARE, failed: ${FAILED[*]:-none}); when all seven points pass: scripts/prepare_submission.sh $REL $COHORT <run dirs>"
fi
