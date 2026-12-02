#!/usr/bin/env bash
# Turn one fast_bench full-run directory into a submission point folder (H200 branch layout):
#   scripts/finalize_point.sh <run_dir> [SUBMISSION_ROOT] [TARGET_COHORT]
# -> $ROOT/runs/deepseek-v4_1-flash_C<C>/ with the client outputs, server_configs/ (logs, resolved configs, provenance,
#    net baseline, README.md), point.yaml (templates/point.yaml.template), system_desc.json, system_power.json.
set -euo pipefail
RUN="${1:?run dir}"; ROOT="${2:-/mnt/llm_data/krai/mlperf/submission}"; COHORT="${3:-2026-11-C0}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BC="$RUN/server_configs/bench_config_resolved.yaml"
C=$(grep -m1 -oE "target_concurrency: *[0-9]+" "$BC" | grep -oE "[0-9]+$")
TRAJ=$(grep -m1 -oE "num_trajectories_to_issue: *[0-9]+" "$BC" | grep -oE "[0-9]+$")
OUT="$ROOT/runs/deepseek-v4_1-flash_C${C:?}"; mkdir -p "$OUT/server_configs"
MODE=perf; [ -f "$RUN/swe_bench_results.json" ] && MODE=both
# ---- client outputs
EV=events.jsonl; [ "${EVENTS:-1}" = 0 ] && EV=   # EVENTS=0: leave events.jsonl out of the tree, so runs create does not upload it
for f in config.yaml report.txt scores.json sample_idx_map.json swe_bench_results.json $EV; do [ -f "$RUN/$f" ] && cp --reflink=auto "$RUN/$f" "$OUT/"; done   # reflink: events.jsonl is 6-26 GB
for d in accuracy metrics performance swe_bench_runs; do [ -d "$RUN/$d" ] && { rm -rf "${OUT:?}/${d:?}"; cp -r "$RUN/$d" "$OUT/$d"; }; done
rm -f "$OUT/metrics/.ready"
# ---- server side
cp "$RUN/server_configs/"model_server*.log "$RUN/server_configs/bench_config_resolved.yaml" "$RUN/server_configs/provenance.txt" "$OUT/server_configs/"
{ echo "# Exact docker run line(s) as launched, one per replica. Where a flag repeats (base flags first, per-point overrides after),"
  echo "# vLLM applies the last occurrence; server_config_resolved.yaml lists the effective values (rule book RB-1)."
  grep -v '^#' "$RUN/server_configs/server_cmd.txt"; } > "$OUT/server_configs/server_cmd.txt"
[ -f "$RUN/server_configs/net_baseline_s.txt" ] && cp "$RUN/server_configs/net_baseline_s.txt" "$OUT/server_configs/"
# rules §6.3: the declared warmup (scripts/warmup_replicas.py); a run without its request log cannot be submitted
for f in warmup_requests.jsonl warmup_summary.json; do
  [ -f "$RUN/server_configs/$f" ] || { echo "ERROR: $RUN/server_configs/$f missing (run predates the declared warmup)" >&2; exit 1; }
  cp "$RUN/server_configs/$f" "$OUT/server_configs/"
done
# router: haproxy (load-aware sticky, scripts/haproxy_router.sh) when its config exists, else nginx split_clients
if [ -f "$RUN/server_configs/haproxy_router.cfg" ]; then
  cp "$RUN/server_configs/haproxy_router.cfg" "$RUN/server_configs/haproxy_router.log" "$OUT/server_configs/"
  ROUTER="HAProxy session router"; ROUTER_AT="HAProxy router"; RFILES="\`haproxy_router.cfg\` / \`haproxy_router.log\`"
  RDESC="\`scripts/haproxy_router.sh\`: the router config as launched (\`balance leastconn\` + stick table on \`X-Session-ID\`: a new conversation goes to the replica with the fewest in-flight requests and stays there) and its per-request log (session, replica, status, time)"
else
  [ -f "$RUN/server_configs/nginx_dp_router.conf" ] && cp "$RUN/server_configs/nginx_dp_router.conf" "$OUT/server_configs/"
  [ -f "$RUN/server_configs/nginx_dp_router.log" ] && cp "$RUN/server_configs/nginx_dp_router.log" "$OUT/server_configs/"   # RB-4: per-request statuses
  ROUTER="nginx session router"; ROUTER_AT="nginx router"; RFILES="\`nginx_dp_router.conf\` / \`nginx_dp_router.log\`"
  RDESC="\`scripts/fast_bench.sh\`: the router config as launched (\`split_clients\` on \`X-Session-ID\`) and its per-request log (time, session, replica, status, request time)"
fi
GRAPHS="HIP graph capture incl. breakable graphs for mixed batches"
grep -q 'cudagraph_mode\\":\\"FULL_DECODE_ONLY' <(tail -1 "$RUN/server_configs/server_cmd.txt" | grep -oE 'cudagraph_mode[^}]*' | tail -1) && GRAPHS="HIP graph capture for decode-only batches (FULL_DECODE_ONLY)"
# server_config_resolved.yaml: the docker run command(s) of server_cmd.txt as YAML (image, env, vLLM args) per replica
python3 - "$RUN/server_configs/server_cmd.txt" "$OUT/server_configs/server_config_resolved.yaml" <<'PY'
import sys, shlex, re
cmds = [l for l in open(sys.argv[1]).read().split("\n") if l.strip() and not l.startswith("#")]
out = ["# vLLM server launch(es) of this point, parsed from server_cmd.txt (the exact docker run command lines).",
       "# One value per flag: the effective one. Where server_cmd.txt repeats a flag (base flags, then per-point overrides),",
       "# vLLM uses the last occurrence; the replica log's \"non-default args\" line confirms the values listed here.", "replicas:"]
for i, line in enumerate(cmds):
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
    out += [f"- replica: {i}", f"  image: {image}", "  env:"] + [f"    {k}: {v}" for k, v in env.items()] + ["  docker_args: " + " ".join(dockargs[2:]) if len(dockargs) > 2 else "  docker_args: ''", "  vllm_args:"]
    # vLLM's argparse keeps the LAST occurrence of a repeated flag (the base flags come first, per-point overrides
    # after them), so emit one key per flag with the effective value and note the overridden base value.
    eff = {}; overridden = {}
    k = 0
    while k < len(vargs):
        a = vargs[k]
        if a.startswith("--") and k + 1 < len(vargs) and not vargs[k+1].startswith("--"): key, val = a[2:], repr(vargs[k+1]); k += 2
        else: key, val = (a[2:] if a.startswith("--") else a), "true"; k += 1
        if key in eff and eff[key] != val: overridden.setdefault(key, []).append(eff[key])
        eff[key] = val
    for key, val in eff.items():
        note = f"  # effective value (last on the command line); overrides {', '.join(overridden[key])}" if key in overridden else ""
        out.append(f"    {key}: {val}{note}")
open(sys.argv[2], "w").write("\n".join(out) + "\n")
PY
# RB-13: no secrets leave the host. Redact any *token / *_key / password / secret value in the copied YAML configs that is not
# already a placeholder (the client itself writes <redacted> in config.yaml).
python3 - "$OUT" <<'PY'
import re, sys, glob
pat = re.compile(r'^(\s*[\w.-]*(?:token|_key|api_key|password|secret)[\w.-]*\s*:\s*)(["\']?)([^"\'#\n]+)\2(\s*(?:#.*)?)$', re.I | re.M)
keep = re.compile(r'^(<redacted>|\$\{[A-Z_][A-Z0-9_]*(:-[^}]*)?\}|null|none|true|false|\d+|\*+|)$', re.I)
for f in glob.glob(sys.argv[1] + "/server_configs/*.yaml") + glob.glob(sys.argv[1] + "/config.yaml"):
    s = open(f).read()
    t = pat.sub(lambda m: m.group(0) if keep.match(m.group(3).strip()) or "tokens" in m.group(1).lower() or "tokenizer" in m.group(1).lower()
                else f'{m.group(1)}"<redacted>"{m.group(4)}', s)
    if t != s: open(f, "w").write(t); print(f"redacted secret field(s) in {f}")
PY
# ---- times: fast_bench.log has [HH:MM:SS] UTC stamps; the date comes from provenance.txt
DAY=$(grep -m1 -oE "[0-9]{4}-[0-9]{2}-[0-9]{2}T" "$RUN/server_configs/provenance.txt" | tr -d T)
T_READY=$(grep -m1 -oE "^\[[0-9:]+\] server ready" "$RUN/fast_bench.log" | grep -oE "[0-9:]{8}")
T_CLIENT=$(grep -m1 -oE "^\[[0-9:]+\] client start" "$RUN/fast_bench.log" | grep -oE "[0-9:]{8}")
READY_UTC="${DAY}T${T_READY}Z"; CLIENT_UTC="${DAY}T${T_CLIENT}Z"
LOG0=$(cd "$RUN/server_configs" && ls model_server*.log | head -1)
TPX=$(echo "$LOG0" | grep -oE "tp[0-9]+" | tr -d tp); NREP=$(echo "$LOG0" | grep -oE "nr[0-9]+" | tr -d nr); [ -n "$NREP" ] || NREP=1; [ -n "$TPX" ] || TPX=8
PER=$(( 8 / NREP )); GPUR=""; for ((i = 0; i < NREP; i++)); do s=$(( i * PER )); e=$(( s + PER - 1 )); r="$s-$e"; [ "$PER" = 1 ] && r="$s"; GPUR+="${GPUR:+, }$r"; done
LAYOUT="${NREP}x TP${TPX} replicas (GPUs $GPUR)"; [ "$NREP" = 1 ] && LAYOUT="1x TP${TPX} (GPUs $GPUR)"
LOGS=$(cd "$RUN/server_configs" && ls model_server*.log | tr '\n' ',' | sed 's/,$//; s/,/, /g')
read -r W_START W_END W_ISSUED W_DONE W_CONC < <(python3 -c "import json; w=json.load(open('$RUN/server_configs/warmup_summary.json')); print(w['first_request_utc'], w['last_completion_utc'], w['requests_issued'], w['requests_completed'], w['max_concurrency'])")
# rules §6.3.3: duration_s runs from the first warmup request to TEST_STARTED = the client's "Starting phase: performance"
# (wall clock; events.jsonl only has monotonic ns), not to the client launch: client init adds ~20-30 s in between
T_STARTED=$(grep -m1 -oE "^[0-9-]{10} [0-9:]{8},[0-9]{3} .* Starting phase: performance" "$RUN/benchmark_client.log" | grep -oE "^[0-9-]{10} [0-9:]{8},[0-9]{3}" | tr ' ,' 'T.' || true)
[ -n "$T_STARTED" ] || { echo "ERROR: no 'Starting phase: performance' line in $RUN/benchmark_client.log (TEST_STARTED for the warmup duration)" >&2; exit 1; }
TEST_STARTED_UTC="${T_STARTED}Z"
W_DUR=$(python3 -c "import datetime as d; f=lambda s: d.datetime.fromisoformat(s.rstrip('Z')); print(round((f('$TEST_STARTED_UTC')-f('$W_START')).total_seconds()))")
# ---- point.yaml
# RB-16: region from the §5.5 bands (scripts/regions.py, identical to the official checker), never a hard-coded map:
# the band name for a SWE-bench point, submitters_choice otherwise. C_max = the template's max_supported_concurrency;
# C_MIN = min(lowest point, 32), passed in by prepare_submission.sh (default 32).
CMAX_T=$(python3 -c "import json;print(json.load(open('$REPO/templates/system_desc.json'))['max_supported_concurrency'])")
REGION=$(python3 "$REPO/scripts/regions.py" --label "$C" "$CMAX_T" "${C_MIN:-32}" "$([ "$MODE" = both ] && echo 1 || echo 0)")
MINDUR=$([ "$C" -le 32 ] && echo 600000 || echo 2400000)
DATASET_TYPE=$([ "$MODE" = both ] && echo "Accuracy + Performance" || echo "Performance")
sed -e "s|{{C}}|$C|g; s|{{REGION}}|$REGION|g; s|{{DATASET_TYPE}}|$DATASET_TYPE|g; s|{{TRAJECTORIES}}|$TRAJ|g; s|{{MIN_DURATION_MS}}|$MINDUR|g; s|{{TARGET_COHORT}}|$COHORT|g; s|{{SERVER_READY_UTC}}|$READY_UTC|g; s|{{CLIENT_START_UTC}}|$CLIENT_UTC|g; s|{{SERVER_LOG}}|$LOG0|g; s|{{LAYOUT}}|$LAYOUT|g; s|{{NREP}}|$NREP|g; s|{{SERVER_LOGS}}|$LOGS|g; s|{{ROUTER_AT}}|$ROUTER_AT|g; s|{{ROUTER}}|$ROUTER|g; s|{{GRAPHS}}|$GRAPHS|g; s|{{WARMUP_DURATION_S}}|$W_DUR|g; s|{{WARMUP_ISSUED}}|$W_ISSUED|g; s|{{WARMUP_COMPLETED}}|$W_DONE|g; s|{{WARMUP_CONCURRENCY}}|$W_CONC|g; s|{{WARMUP_START_UTC}}|$W_START|g; s|{{WARMUP_END_UTC}}|$W_END|g; s|{{TEST_STARTED_UTC}}|$TEST_STARTED_UTC|g" \
  "$REPO/templates/point.yaml.template" | grep -v "^#" > "$OUT/point.yaml"
cp "$REPO/templates/system_power.json" "$OUT/"
python3 "$REPO/scripts/system_desc_point.py" "$OUT" "$REPO/templates/system_desc.json"   # shared template + this point's TP/PP/EP/DP, batch, config_summary
# ---- gates for the README
ACC=$(grep -oE "^ *performance: [0-9.]+" "$RUN/report.txt" | grep -oE "[0-9.]+$" | head -1 || true)
OSL=$(python3 -c "import json; j=json.load(open('$RUN/performance/result_summary.json')); b=(j.get('output_sequence_lengths_full_run') or {}).get('output_sequence_lengths') or {}; print(b.get('avg','n/a'))" 2>/dev/null || echo n/a)
SWE=$(grep -oE "^ *swe_bench: [0-9.]+" "$RUN/report.txt" | grep -oE "[0-9.]+$" | head -1 || true)
DUR=$(grep -oE "^Duration: [0-9.]+" "$RUN/report.txt" | grep -oE "[0-9.]+" || true)
CAP=$(grep -oE -- "--max-num-seqs [0-9]+" "$RUN/server_configs/server_cmd.txt" | head -1 | grep -oE "[0-9]+$" || true)
cat > "$OUT/server_configs/README.md" <<MD
# C$C server_configs

- Point: concurrency $C, region \`$REGION\`, \`--mode $MODE\`: performance$( [ $MODE = both ] && echo ", inline accuracy and SWE-bench" || echo " and inline accuracy" ).
- Server: $LAYOUT behind an $ROUTER on :9000, no expert parallelism, DSpark k=5 (adaptive verification off), $TRAJ trajectories$( [ -n "$CAP" ] && [ "$CAP" != 1024 ] && echo "; --max-num-seqs $CAP per replica (see docs/reviewer_notes.md)" ).
- Image: $(awk '/^image:/{print $2}' "$RUN/server_configs/provenance.txt") (frozen patch stack, see shared/docs/software_disclosure.md).
- Times (UTC): all replicas and the router healthy at $READY_UTC; warmup $W_START to $W_END ($W_ISSUED synthetic requests, see point.yaml); client started at $CLIENT_UTC, TEST_STARTED (its \`Starting phase: performance\`) at $TEST_STARTED_UTC (the client writes \`test_started_at: 0\`, so these are the wall-clock times). Client duration: ${DUR:-n/a} s.
- Gates: inline accuracy ${ACC:-n/a} (report.txt), full-run OSL ${OSL} (result_summary.json)$( [ -n "$SWE" ] && echo ", SWE-bench $SWE" ).

| File | Where it comes from | What it is for |
|---|---|---|
| \`server_cmd.txt\` / \`server_config_resolved.yaml\` | \`scripts/fast_bench.sh\`: the exact \`docker run\` of each replica, and the same parsed into YAML | All vLLM flags and env for this point |
| \`bench_config_resolved.yaml\` | \`scripts/fast_bench.sh\`: \`templates/bench_config.yaml.template\` rendered with this point's concurrency and trajectories | Input to \`inference-endpoint benchmark from-config\` |
| \`$LOGS\` | stdout/stderr of the $NREP vLLM replica container(s), launch to shutdown | Server-side evidence (see below) |
| $RFILES | $RDESC | Request routing |
| \`provenance.txt\` | \`scripts/fast_bench.sh\`, once all servers are healthy, before the client starts | Host, image, patch list, workspace commit, layout |
| \`net_baseline_s.txt\` | same script: 20 sequential \`GET /health\` through the router before the client | §2.1.1 measured baseline latency |
| \`warmup_requests.jsonl\` / \`warmup_summary.json\` | \`scripts/warmup_replicas.py\`, after the baseline probes, before the client: one row per warmup request (port, phase, prompt/completion tokens, status, times) | §6.3 declared warmup ($W_ISSUED synthetic requests, $W_START to $W_END) |

Useful lines in the server logs: \`non-default args:\` (parsed vLLM arguments incl. \`speculative_config\`), \`Using 'AITER_TRITON_MXFP4_BF16' Mxfp4 MoE backend\`
(the patched MoE path), \`Capturing CUDA graphs\` / \`Application startup complete\` (ready), \`Avg generation throughput ... Running: ... GPU KV cache usage\`
(10 s engine stats), \`SpecDecoding metrics\` (DSpark acceptance). The client's own outputs are one level up: \`config.yaml\`, \`report.txt\`,
\`performance/result_summary.json\`, \`accuracy/\`, \`scores.json\`$( [ $MODE = both ] && echo ", \`swe_bench_results.json\`" ).
MD
echo "finalized $OUT (C=$C mode=$MODE traj=$TRAJ region=$REGION ready=$READY_UTC client=$CLIENT_UTC test_started=$TEST_STARTED_UTC warmup=${W_DUR}s acc=${ACC:-n/a} osl=$OSL swe=${SWE:-n/a})"
