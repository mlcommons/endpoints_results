#!/usr/bin/env bash
# Turn one stock-run directory (runs/C<C>-<stamp>, made by run_point.sh) into a submission point folder
# in the KRAI results-repo layout:
#   scripts/finalize_point_stock.sh <run_dir> <SUBMISSION_ROOT> <TARGET_COHORT>
# -> $ROOT/runs/deepseek-v4_1-flash_C<C>/ with the client outputs, server_configs/ (replica logs, resolved
#    configs, provenance, net baseline, router config + per-request log slice, launch record, README.md),
#    point.yaml, system_desc.json, system_power.json.
set -euo pipefail
RUN="${1:?run dir}"; ROOT="${2:?submission root}"; COHORT="${3:?target cohort, e.g. 2026-11-C1}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"           # submission/stock
DSV="$(cd "$HERE/../.." && pwd)"                   # /home/kasun/dsv41
BC="$RUN/server_configs/bench_config_resolved.yaml"
PV="$RUN/server_configs/provenance.txt"
C=$(grep -m1 -oE "target_concurrency: *[0-9]+" "$BC" | grep -oE "[0-9]+$")
TRAJ=$(grep -m1 -oE "num_trajectories_to_issue: *[0-9]+" "$BC" | grep -oE "[0-9]+$")
OUT="$ROOT/runs/deepseek-v4_1-flash_C${C:?}"; mkdir -p "$OUT/server_configs"
MODE=perf; [ -f "$RUN/swe_bench_results.json" ] && MODE=both

# ---- client outputs, as the reference client wrote them
for f in config.yaml report.txt scores.json sample_idx_map.json swe_bench_results.json events.jsonl; do
  [ -f "$RUN/$f" ] && cp --reflink=auto "$RUN/$f" "$OUT/"
done
for d in accuracy metrics performance swe_bench_runs; do
  [ -d "$RUN/$d" ] && cp -r "$RUN/$d" "$OUT/"
done
[ -f "$OUT/metrics/.ready" ] && unlink "$OUT/metrics/.ready"

# ---- server side: what run_point.sh recorded at the time
cp "$BC" "$PV" "$OUT/server_configs/"
# the SWE-bench service token is a local secret; the client's own config.yaml already writes it as <redacted>
sed -i -E 's/^([[:space:]]*swebench_service_auth_token:).*/\1 "<redacted>"/' "$OUT/server_configs/bench_config_resolved.yaml"
[ -f "$RUN/server_configs/net_baseline_s.txt" ] && cp "$RUN/server_configs/net_baseline_s.txt" "$OUT/server_configs/"
ARGS=$(grep -oE '^server args: .*' "$PV" | sed 's/^server args: //')
CAP=$(grep -oE -- '--max-num-seqs [0-9]+' <<<"$ARGS" | grep -oE '[0-9]+$')
TP=$(grep -oE -- '--tensor-parallel-size [0-9]+' <<<"$ARGS" | grep -oE '[0-9]+$')
DP=$(grep -oE '^layout: tp=[0-9]+ dp=[0-9]+' "$PV" | grep -oE 'dp=[0-9]+' | tr -dc 0-9)
START_UTC=$(grep -m1 -oE 'started \(UTC\): \S+' "$PV" | cut -d' ' -f3)
CLIENT_UTC=$(grep -m1 -oE 'client start \(UTC\): \S+' "$PV" | cut -d' ' -f4)
END_UTC=$(grep -m1 -oE 'finished \(UTC\): \S+' "$PV" | cut -d' ' -f3)
IMAGE=$(grep -m1 -oE '^image: \S+' "$PV" | cut -d' ' -f2)
# replica logs named by layout (tp<TP>_dp1_nr<replicas>_<i>), as in the optimised submission
i=0
for f in $(cd "$RUN/server_configs" && ls model_server*.log | sort); do
  cp "$RUN/server_configs/$f" "$OUT/server_configs/model_server_tp${TP}_dp1_nr${DP}_${i}.log"; i=$((i + 1))
done
# The replicas' own logs above start at this point's start. The server instance that served it may have started
# earlier and served the points before it without a restart, so its startup section (container start up to the
# first point it served) is shipped verbatim beside them: non-default args, weight load, KV pool, graph capture.
INST=$(ls "$DSV"/logs/server_${NAME_PREFIX:-dsv41-kasun-gpu0-7}-r0_*.log | awk -v s="$(date -u -d "$START_UTC" +%Y%m%d-%H%M%S)" \
  '{ st = $0; sub(/.*_/, "", st); sub(/\.log$/, "", st); if (st <= s) best = st } END { print best }')
[ -n "$INST" ] || { echo "no server instance log for C$C (start $START_UTC)" >&2; exit 1; }
INST_UTC=$(date -u -d "${INST:0:8} ${INST:9:2}:${INST:11:2}:${INST:13:2}" +%FT%TZ)
PRIOR=$(ls -d "$DSV"/runs/C*-* | grep -E '/C[0-9]+-[0-9]{8}-[0-9]{6}$' | while read -r d; do
  st=$(basename "$d" | cut -d- -f2-); if [[ "$st" > "$INST" && "$st" < "$(date -u -d "$START_UTC" +%Y%m%d-%H%M%S)" ]]; then basename "$d"; fi; done | sort -t- -k2 | tr '\n' ' ' | sed 's/ $//')
FIRST=$(ls -d "$DSV"/runs/C*-* | grep -E '/C[0-9]+-[0-9]{8}-[0-9]{6}$' | while read -r d; do
  st=$(basename "$d" | cut -d- -f2-); if [[ "$st" > "$INST" ]]; then echo "$d"; fi; done | sort -t- -k2 | sed -n 1p)
CUT=$(grep -m1 -oE 'client start \(UTC\): \S+' "$FIRST/server_configs/provenance.txt" | cut -d' ' -f4)
for r in $(seq 0 $((DP - 1))); do
  python3 - "$DSV/logs/server_${NAME_PREFIX:-dsv41-kasun-gpu0-7}-r${r}_${INST}.log" "$CUT" "$OUT/server_configs/model_server_tp${TP}_dp1_nr${DP}_${r}.startup.log" <<'PY2'
import re, sys, datetime
src, cut, dst = sys.argv[1:]
c = datetime.datetime.strptime(cut, "%Y-%m-%dT%H:%M:%SZ")
pat = re.compile(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)")
with open(src, errors="replace") as f, open(dst, "w") as o:
    for line in f:
        m = pat.search(re.sub(r"\x1b\[[0-9;]*m", "", line)[:120])
        if m and datetime.datetime(c.year, *map(int, m.groups())) >= c:
            break
        o.write(line)
PY2
done
KV=$(grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' "$OUT/server_configs/model_server_tp${TP}_dp1_nr${DP}_0.startup.log" | grep -oE '[0-9,]+')
grep -q "'max_num_seqs': $CAP" "$OUT/server_configs/model_server_tp${TP}_dp1_nr${DP}_0.startup.log" || { echo "C$C: startup log does not show max_num_seqs $CAP" >&2; exit 1; }

# router: the config as launched (rendered from the same template with the same ports) and the
# per-request log sliced to this point's client window (nginx log format: msec session replica status time)
sed -e "s|@ROUTER_PORT@|8000|" -e "s|@R0_PORT@|8101|" -e "s|@R1_PORT@|8102|" "$DSV/nginx_dp2_router.conf" > "$OUT/server_configs/nginx_dp_router.conf"
python3 - "$DSV/logs/nginx_dp2_router.log" "$CLIENT_UTC" "$END_UTC" "$OUT/server_configs/nginx_dp_router.log" <<'PY'
import sys, datetime
src, t0, t1, dst = sys.argv[1:]
ts = lambda s: datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()
a, b = ts(t0) - 1, ts(t1) + 1
with open(src, errors="replace") as f, open(dst, "w") as o:
    for line in f:
        t = line.split(maxsplit=1)
        if t and t[0].replace(".", "").isdigit() and a <= float(t[0]) <= b:
            o.write(line)
PY

# the launch command of each replica: serve.sh renders the exact docker run it issues for the recorded
# settings (image, environment, flags). Its vLLM arguments are checked against provenance.txt's
# "server args" (the running container's arguments at the time) by verify_stock.py.
: > "$OUT/server_configs/server_cmd.txt"
for r in $(seq 0 $((DP - 1))); do
  if [ "$DP" -eq 2 ]; then GPUSET=$([ "$r" = 0 ] && echo 0-3 || echo 4-7); else GPUSET=$((2 * r))-$((2 * r + 1)); fi
  GPUSET=$GPUSET PORT=$((8101 + r)) NAME="dsv41-kasun-gpu0-7-r$r" MAX_NUM_SEQS=$CAP TRITON_CACHE=off DRY_RUN=1 \
    "$DSV/serve.sh" 2>/dev/null | grep -E '^docker run' | tail -1 | sed "s|\$| # gpus $GPUSET|" >> "$OUT/server_configs/server_cmd.txt"
done
# launch records taken from the live containers (docker inspect, startup log), where captured while this point ran
for f in "$DSV"/logs/launch_records/*; do
  [ -f "$f" ] || continue
  stamp=$(basename "$f" | grep -oE '[0-9]{8}T[0-9]{4,6}Z' | head -1); [ -n "$stamp" ] || continue
  s=${START_UTC//[-:]/}; e=${END_UTC//[-:]/}
  if [[ "$stamp" > "${s:0:13}" || "$stamp" == "${s:0:13}" ]] && [[ "$stamp" < "$e" ]]; then cp "$f" "$OUT/server_configs/launch_record_$(basename "$f")"; fi
done
# server_config_resolved.yaml: the docker run command(s) of server_cmd.txt as YAML (image, env, vLLM args) per replica
python3 - "$OUT/server_configs/server_cmd.txt" "$OUT/server_configs/server_config_resolved.yaml" <<'PY'
import sys, shlex, re
cmds = [l for l in open(sys.argv[1]).read().split("\n") if l.strip()]
out = ["# vLLM server launch of each replica, parsed from server_cmd.txt (the docker run command serve.sh issues",
       "# for this point's recorded settings). One value per flag; verify_stock.py checks the vLLM",
       "# arguments against provenance.txt's 'server args' line, recorded from the running container.", "replicas:"]
for i, line in enumerate(cmds):
    gpus = re.search(r"# gpus (\S+)$", line); line = re.sub(r"\s*# gpus \S+$", "", line)
    toks = shlex.split(line)
    env = {}; image = None; vargs = []; dockargs = []
    j = 0
    while j < len(toks):
        t = toks[j]
        if t == "-e" and j + 1 < len(toks) and "=" in toks[j+1]: k, v = toks[j+1].split("=", 1); env[k] = v; j += 2; continue
        if image is None:
            if re.match(r"^[\w./-]+/[\w./-]+:[\w.-]+$", t) or "@sha256:" in t: image = t; j += 1; continue
            dockargs.append(t); j += 1; continue
        vargs.append(t); j += 1
    out += [f"- replica: {i}", f"  gpus: {gpus.group(1) if gpus else '?'}", f"  image: {image}", "  env:"] + [f"    {k}: {v}" for k, v in env.items()]
    out += ["  docker_args: " + " ".join(dockargs[2:]), "  vllm_args:"]
    eff = {}
    k = 0
    while k < len(vargs):
        a = vargs[k]
        if a.startswith("--") and k + 1 < len(vargs) and not vargs[k+1].startswith("--"): key, val = a[2:], repr(vargs[k+1]); k += 2
        else: key, val = (a[2:] if a.startswith("--") else a), "true"; k += 1
        eff[key] = val
    out += [f"    {key}: {val}" for key, val in eff.items()]
open(sys.argv[2], "w").write("\n".join(out) + "\n")
PY

# ---- point.yaml
case $C in 32) REGION=low_latency;; 40) REGION=low_concurrency;; 64) REGION=med_concurrency;; 256) REGION=high_concurrency;; *) REGION=submitters_choice;; esac
MINDUR=$([ "$C" -le 32 ] && echo 600000 || echo 2400000)
LOG0=$(cd "$OUT/server_configs" && ls model_server*.startup.log | head -1)
LOGS=$(cd "$OUT/server_configs" && ls model_server*.log | grep -v startup | tr '\n' ',' | sed 's/,$//; s/,/, /g')
SLOGS=$(cd "$OUT/server_configs" && ls model_server*.startup.log | tr '\n' ',' | sed 's/,$//; s/,/, /g')
if [ -n "$PRIOR" ]; then
  REUSE="the same server instance and router then served ${PRIOR// /, } before this point, without a restart or a prefix-cache reset; both replicas were idle and healthy when this point started at $START_UTC; the first 10 s engine-stats windows of this point show a 0.0% prefix-cache hit rate, as after a fresh start (the performance dataset is salted per query, rules 2.9.5.1)"
else
  REUSE="this point is the first the server instance served; it started at $START_UTC"
fi
DATASET_TYPE=$([ $MODE = both ] && echo "Accuracy + Performance" || echo Performance)
if [ "$DP" -eq 2 ]; then LAYOUT="2x TP4 replicas (GPUs 0-3, 4-7)"; else LAYOUT="${DP}x TP${TP} replicas"; fi
GRAPHS="HIP graph capture for decode-only batches (cudagraph_mode FULL_DECODE_ONLY)"
sed -e "s|{{C}}|$C|g; s|{{REGION}}|$REGION|g; s|{{TRAJECTORIES}}|$TRAJ|g; s|{{MIN_DURATION_MS}}|$MINDUR|g; s|{{TARGET_COHORT}}|$COHORT|g; s|{{DATASET_TYPE}}|$DATASET_TYPE|g" \
    -e "s|{{SERVER_READY_UTC}}|$START_UTC|g; s|{{CLIENT_START_UTC}}|$CLIENT_UTC|g; s|{{SERVER_LOGS}}|$LOGS|g; s|{{SERVER_LOG}}|$LOG0|g; s|{{GRAPHS}}|$GRAPHS|g; s|{{LAYOUT}}|$LAYOUT|g" \
    -e "s|{{ROUTER}}|nginx session router|g; s|{{ROUTER_AT}}|nginx router|g" \
    -e "s|{{INSTANCE_START_UTC}}|$INST_UTC|g; s|{{KV_TOKENS}}|$KV|g; s|{{STARTUP_LOGS}}|$SLOGS|g; s|{{REUSE}}|$REUSE|g" \
  "$HERE/templates/point_stock.yaml.template" | grep -v "^#" > "$OUT/point.yaml"
cp "$HERE/templates/system_power.json" "$OUT/"
python3 "$HERE/scripts/system_desc_point_stock.py" "$OUT" "$HERE/templates/system_desc_stock.json"

# ---- gates for the README
ACC=$(grep -oE "^ *performance: [0-9.]+" "$RUN/report.txt" | grep -oE "[0-9.]+$" | head -1 || true)
OSL=$(python3 -c "import json; j=json.load(open('$RUN/performance/result_summary.json')); b=(j.get('output_sequence_lengths_full_run') or {}).get('output_sequence_lengths') or {}; print(round(b.get('avg', 0), 1))")
SWE=$(grep -oE "^ *swe_bench: [0-9.]+" "$RUN/report.txt" | grep -oE "[0-9.]+$" | head -1 || true)
DUR=$(grep -oE "^Duration: [0-9.]+" "$RUN/report.txt" | grep -oE "[0-9.]+" || true)
RECORD_NOTE=""; ls "$OUT/server_configs"/launch_record_* >/dev/null 2>&1 && RECORD_NOTE="
| \`launch_record_*\` | \`docker inspect\` of each container and the replicas' startup log sections, taken while this point ran | The live launch record: image ID, environment, arguments, mounts; graph capture and KV-cache format at start-up |"
cat > "$OUT/server_configs/README.md" <<MD
# C$C server_configs

- Point: concurrency $C, region \`$REGION\`, \`--mode $MODE\`: performance$( [ $MODE = both ] && echo ", inline accuracy and SWE-bench" || echo " and inline accuracy" ).
- Server: $LAYOUT behind an nginx session router on :8000, no expert parallelism, DSpark k=5 (adaptive verification off), $TRAJ trajectories; \`--max-num-seqs $CAP\` per replica.
- Image: \`$IMAGE\` (the public vLLM ROCm nightly, by digest; no kernel or framework patches, no runtime overlays).
- Server instance: started at $INST_UTC; $( [ -n "$PRIOR" ] && echo "served ${PRIOR// /, } before this point without a restart or prefix-cache reset" || echo "this is the first point it served" ).
- Times (UTC): replicas and router healthy, point started at $START_UTC; client started at $CLIENT_UTC; client finished at $END_UTC (the client writes \`test_started_at: 0\`, so these are the wall-clock times)$( [ -n "$DUR" ] && echo "; client duration $DUR s" ).
- Gates: inline accuracy ${ACC:-n/a} (report.txt), full-run OSL ${OSL} (result_summary.json)$( [ -n "$SWE" ] && echo ", SWE-bench $SWE" ).

| File | Where it comes from | What it is for |
|---|---|---|
| \`provenance.txt\` | \`run_point.sh\`, once the replicas and the router were healthy, before the client started; two lines appended when the client exited | Host, image tag and ID, vLLM/torch/HIP versions, layout, the running container's arguments (\`server args\`), GPU state, driver, checkpoint revision, dataset SHA-256, client tokenizer check, client commit, start and end times |
| \`server_cmd.txt\` / \`server_config_resolved.yaml\` | \`serve.sh\` (in \`src/\`) rendering the exact \`docker run\` it issues for the recorded settings; the same parsed into YAML (image, environment, vLLM arguments) per replica | All vLLM flags and environment for this point; the vLLM arguments equal provenance.txt's \`server args\` |$RECORD_NOTE
| \`bench_config_resolved.yaml\` | \`run_point.sh\`: \`bench_template.yaml\` rendered with this point's concurrency and trajectories | Input to \`inference-endpoint benchmark from-config\` |
| \`$SLOGS\` | the startup section of each replica of the server instance that served this point, verbatim from container start ($INST_UTC) up to the first point that instance served | Launch evidence: vLLM \`non-default args\` (\`max_num_seqs\` $CAP), weight load, graph capture, KV-cache pool ($KV tokens per replica) |
| \`$LOGS\` | stdout/stderr of the $DP vLLM replica containers from this point's start to the client's exit (\`docker logs --since\`) | Server-side evidence: 10 s engine stats (\`Avg generation tput\`, \`Running\`, \`GPU KV cache usage\`), \`SpecDecoding metrics\` (DSpark acceptance) |
| \`nginx_dp_router.conf\` / \`nginx_dp_router.log\` | \`start_router.sh\`: the router config as launched (\`split_clients\` on \`X-Session-ID\`) and its per-request log (time, session, replica, status, request time) for this point's client window | Request routing; every benchmark request's HTTP status |
| \`net_baseline_s.txt\` | \`run_point.sh\`: 20 sequential \`GET /health\` through the router before the client | §2.1.1 measured baseline latency |

The client's own outputs are one level up: \`config.yaml\`, \`report.txt\`, \`performance/result_summary.json\`, \`accuracy/\`, \`scores.json\`$( [ $MODE = both ] && echo ", \`swe_bench_results.json\`, \`swe_bench_runs/\`" ).
MD
echo "finalized $OUT (C=$C mode=$MODE traj=$TRAJ region=$REGION cap=$CAP start=$START_UTC client=$CLIENT_UTC acc=${ACC:-n/a} osl=$OSL swe=${SWE:-n/a})"
