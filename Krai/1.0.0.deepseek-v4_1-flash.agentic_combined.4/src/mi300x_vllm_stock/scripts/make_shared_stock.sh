#!/usr/bin/env bash
# Build the stock submission's shared/ tree (--shared-src + --shared-docs for the PRISM CLI and the results branch):
#   scripts/make_shared_stock.sh <SUBMISSION_ROOT>   -> $ROOT/shared/{src/mi300x_vllm_stock,docs}
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; DSV="$(cd "$HERE/../.." && pwd)"; ROOT="${1:?submission root}"
SRC="$ROOT/shared/src/mi300x_vllm_stock"; DOCS="$ROOT/shared/docs"
mkdir -p "$SRC/scripts" "$SRC/docker" "$DOCS"
cp "$DSV"/{serve.sh,run_point.sh,baseline.sh,stock_tail.sh,start_router.sh,check_point.py,regions.py} "$SRC/scripts/"
cp "$DSV/nginx_dp2_router.conf" "$DSV/bench_template.yaml" "$SRC/"
cp "$HERE"/scripts/{finalize_point_stock.sh,system_desc_point_stock.py,verify_stock.py,make_shared_stock.sh,prepare_stock.sh} "$SRC/scripts/"
mkdir -p "$SRC/templates"; cp "$HERE/templates/point_stock.yaml.template" "$HERE/templates/system_desc_stock.json" "$HERE/templates/system_power.json" "$SRC/templates/"
grep -oE '^IMAGE=\$\{IMAGE:-[^}]+' "$DSV/serve.sh" | sed 's/^IMAGE=${IMAGE:-//' > "$SRC/docker/IMAGE"
cp "$HERE/templates/stock_docs/"*.md "$DOCS/"
cat > "$SRC/README.md" <<'MD'
# Krai MI300X MLPerf Endpoints v1.0 — DeepSeek-V4.1-Flash on 8x AMD Instinct MI300X, stock vLLM

The public vLLM ROCm nightly image, unmodified (`docker/IMAGE`: tag and digest), serving the approved checkpoint with
InferenceX's validated MI300X recipe for this model. Layout at every point: two independent vLLM TP4 replicas (GPUs 0-3
and 4-7) behind an nginx session router on :8000; the reference client runs on the same node.

## Reproduce a point

1. Pull the image by digest (`docker/IMAGE`); place the checkpoint `deepseek-ai/DeepSeek-V4.1-Flash@dba1be0` at the
   `MODEL_DIR` named in `scripts/serve.sh`; build the client tokenizer directory (the checkpoint's `tokenizer.json`,
   `tokenizer_config.json` and the model's HF `chat_template.jinja`) at the path named in `bench_template.yaml`.
2. Start the SWE-bench service for the mandatory points (`--mode both`):
   `python -m inference_endpoint.evaluation.swebench_service --host 127.0.0.1 --port 18080 --auth-token $SWEBENCH_SERVICE_AUTH_TOKEN`.
3. Start the replicas and the router: `GPUSET=0-7 MAX_NUM_SEQS=<1024|192> TRITON_CACHE=off scripts/serve.sh`
   (1024 at C32-C256, 192 at C384 and C512). `serve.sh` with `DRY_RUN=1` prints the exact `docker run` it issues.
4. Run one point with the reference client: `CONTAINER=dsv41-$USER-gpu0-7 scripts/run_point.sh <C> official [mandatory] <trajectories>`
   (613 trajectories at C32-C64, 1226 at C128, 1839 at C256, 2452 at C384, 3065 at C512; `mandatory` adds SWE-bench).
   This renders `bench_template.yaml`, records `provenance.txt` and `net_baseline_s.txt` once the server is healthy, then runs
   `inference-endpoint benchmark from-config` (mlcommons/endpoints `d3c57f2`). `scripts/baseline.sh` chains C32-C256;
   `scripts/stock_tail.sh` runs C384 and C512.
5. `scripts/finalize_point_stock.sh <run_dir> <root> <cohort>` writes the submission folder; `scripts/verify_stock.py <root>/runs`
   checks every gate; `scripts/check_point.py <run_dir>` checks one run against the rules.

Server flags (every point; only `--max-num-seqs` differs): `--tensor-parallel-size 4 --moe-backend aiter --gpu-memory-utilization 0.9
--engram-config '{"cpu_offload":true}' --language-model-only --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41
--enable-auto-tool-choice --reasoning-parser deepseek_v41 --speculative-config '{"method":"dspark","num_speculative_tokens":5,
"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}' --max-model-len 1048576
--max-cudagraph-capture-size 1024 --max-num-batched-tokens 8192 --no-swa-bounded-replay --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`,
environment `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 VLLM_USE_RUST_FRONTEND=1 OMP_NUM_THREADS=1`.
MD
echo "shared tree at $ROOT/shared:"; find "$ROOT/shared" -maxdepth 3 -type d | sed "s|$ROOT/||"
