#!/usr/bin/env bash
# Pre-flight before launching the benchmark client against a vLLM server.
#  1. /health returns 200
#  2. one warm chat request with a tool + thinking (JITs the 14 Triton kernels so the
#     [skipped with PREFLIGHT_WARM=0: full runs warm and log every replica in scripts/warmup_replicas.py instead]
#     client's 60 s worker-init window is not spent compiling); response must parse
#  3. pinned tokenizer dir and client image present
# Usage: scripts/preflight.sh [port] [model_name]
set -uo pipefail
PORT="${1:-9000}"
MODEL="${2:-deepseek-ai/DeepSeek-V4.1-Flash}"
TOK_DIR="${TOK_DIR:-/mnt/llm_data/krai/models/DeepSeek-V4.1-Flash-tokenizer}"
CLIENT_IMAGE="${CLIENT_IMAGE:-wongcannan/mlperf-endpoints:v1.1}"
fail() { echo "[preflight] FAIL: $*" >&2; exit 1; }

code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "http://localhost:$PORT/health" || true)
[ "$code" = "200" ] || fail "/health returned '$code' on port $PORT"
echo "[preflight] health OK"

for f in tokenizer.json tokenizer_config.json chat_template.jinja; do
  [ -f "$TOK_DIR/$f" ] || fail "missing $TOK_DIR/$f"
done
echo "[preflight] tokenizer dir OK ($TOK_DIR)"
docker image inspect "$CLIENT_IMAGE" >/dev/null 2>&1 || fail "client image $CLIENT_IMAGE not present"
echo "[preflight] client image OK"

if [ "${PREFLIGHT_WARM:-1}" = 0 ]; then echo "[preflight] warm request skipped (declared warmup done by scripts/warmup_replicas.py)"; echo "[preflight] READY"; exit 0; fi
body=$(cat << JSON
{"model":"$MODEL","max_tokens":64,"temperature":1.0,"top_p":0.95,
 "chat_template_kwargs":{"thinking":true,"reasoning_effort":"max"},
 "tools":[{"type":"function","function":{"name":"read_file","description":"Read a file",
   "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],
 "messages":[{"role":"user","content":"Read the file notes.txt and tell me its first line."}]}
JSON
)
t0=$(date +%s.%N)
resp=$(curl -s --max-time 600 -H 'Content-Type: application/json' "http://localhost:$PORT/v1/chat/completions" -d "$body" || true)
dt=$(echo "$(date +%s.%N) - $t0" | bc)
echo "$resp" | python3 -c 'import sys,json; d=json.load(sys.stdin); c=d["choices"][0]; m=c["message"]; print("[preflight] warm request OK: finish=%s tool_calls=%d completion_tokens=%s" % (c.get("finish_reason"), len(m.get("tool_calls") or []), d.get("usage",{}).get("completion_tokens")))' \
  || fail "warm request did not return a parseable chat completion: ${resp:0:300}"
printf '[preflight] warm request latency %.1f s\n' "$dt"
echo "[preflight] READY"
