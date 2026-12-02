#!/usr/bin/env bash
# Build the submission's shared/ tree (--shared-src + --shared-docs for the PRISM CLI and the results branch):
#   scripts/make_shared.sh [SUBMISSION_ROOT]   (default /mnt/llm_data/krai/mlperf/submission)  -> $ROOT/shared/{src/mi300x_vllm,docs}
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; ROOT="${1:-/mnt/llm_data/krai/mlperf/submission}"
SRC="$ROOT/shared/src/mi300x_vllm"; DOCS="$ROOT/shared/docs"; rm -rf "${SRC:?}" "${DOCS:?}"; mkdir -p "$SRC/scripts" "$SRC/docker" "$DOCS"
cp "$REPO"/scripts/{fast_bench.sh,apply_patches.sh,build_frozen_image.sh,full_runs_20261021.sh,finalize_point.sh,make_shared.sh,verify_submission.py,system_desc_point.py,regions.py,official_check.py,prepare_submission.sh,make_results_branch.sh,regen_patch_002.py,haproxy_router.sh,full_c512_tp2x4_haproxy_20261025.sh,run_full_submission.sh,preflight.sh,prewarm_weights.sh,warmup_replicas.py} "$SRC/scripts/"
cp -r "$REPO/templates" "$SRC/templates"; rm -rf "$SRC/templates/shared_docs"
# only the patches baked into the frozen image (docker/frozen.lock), not the working MANIFEST or reverted/candidate dirs
FROZEN_IDS=$(awk '/^patches:/{print $2}' "$REPO/docker/frozen.lock" | tr ',' ' ')
mkdir -p "$SRC/patches"; cp "$REPO/patches/README.md" "$SRC/patches/"
for id in $FROZEN_IDS; do rsync -a --exclude 'orig/' --exclude '__pycache__/' --exclude '*.pyc' "$REPO/patches/$id/" "$SRC/patches/$id/"; done
{ echo "# KEPT patches baked into the frozen image, applied in this order (from docker/frozen.lock)."; for id in $FROZEN_IDS; do echo "$id"; done; } > "$SRC/patches/MANIFEST"
cp -r "$REPO/configs" "$SRC/configs"; cp "$REPO/docker/frozen.lock" "$SRC/docker/"
# the Dockerfile exactly as build_frozen_image.sh renders it (overlay/ = the effective MANIFEST overlay, patches_src/ = patches/)
REL=$(awk '/^release:/{print $2}' "$REPO/docker/frozen.lock"); BASE=$(awk '/^base_digest:/{print $2}' "$REPO/docker/frozen.lock"); IDS=$(awk '/^patches:/{print $2}' "$REPO/docker/frozen.lock"); HASH=$(awk '/^overlay_sha:/{print $2}' "$REPO/docker/frozen.lock")
mkdir -p "$SRC/docker/overlay"
while IFS= read -r line; do src="${line%%:*}"; rest="${line#*:}"; dst="${rest%%:*}"; mkdir -p "$SRC/docker/overlay/$(dirname "$dst")"; cp "$src" "$SRC/docker/overlay/$dst"; done < <(SKIP_MANIFEST=1 "$REPO/scripts/apply_patches.sh" mounts $FROZEN_IDS 2>/dev/null)
cat > "$SRC/docker/Dockerfile" <<DF
# Frozen patch stack for the KRAI MLPerf Endpoints submission (DeepSeek-V4.1-Flash, 8x MI300X)${REL:+, release ${REL}}.
# Base: the pinned vLLM ROCm nightly, by digest. Patches: ${IDS} (see /opt/krai/patches for META + diffs).
# Build: docker build -t krai/vllm-openai-rocm-dsv41:frozen -f docker/Dockerfile .   (context = this directory's parent)
FROM ${BASE}
COPY docker/overlay/ /
COPY patches/ /opt/krai/patches/
LABEL org.krai.mlperf.base_digest="${BASE}" org.krai.mlperf.patches="${IDS}" org.krai.mlperf.overlay_sha="${HASH}"${REL:+ org.krai.mlperf.release="${REL}"}
DF
cp "$REPO/templates/shared_docs/"*.md "$DOCS/"
cat > "$SRC/README.md" <<'MD'
# Krai MI300X MLPerf Endpoints v1.0 — DeepSeek-V4.1-Flash on 8x AMD Instinct MI300X (vLLM)

Layout: C32–C384 two independent vLLM TP4 replicas (GPUs 0-3, 4-7) behind an nginx session router on :9000; C512 four TP2 replicas
(GPUs 0-1, 2-3, 4-5, 6-7) behind an HAProxy load-aware session router on :9000 (see docs/reviewer_notes.md). The reference client runs on the same node.

## Reproduce a point
1. Build the server image from the pinned base digest: `docker build -t krai/vllm-openai-rocm-dsv41:frozen -f docker/Dockerfile .`
   (`docker/frozen.lock` records the digest, the patch list and the overlay hash; `patches/*/META.yaml` the measurements and PR links).
2. Start the SWE-bench service (`--mode both` points): `python -m swebench_service --host 127.0.0.1 --port 18080 --auth-token $SWEBENCH_SERVICE_AUTH_TOKEN`.
3. Run one point with the same driver used for the submission:
   `IMAGE=krai/vllm-openai-rocm-dsv41:frozen scripts/fast_bench.sh <tag> -c <C> --no-patches --replicas 2
    --template templates/bench_config.yaml.template --mode both|perf --trajectories <613|1226>`  (C32–C384)
   C512: `scripts/full_c512_tp2x4_haproxy_20261025.sh` (the same driver with `ROUTER=haproxy --replicas 4`, `--gpu-memory-utilization 0.95
    --max-num-seqs 192 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`, `--mode both --trajectories 2452`)
   This starts the replicas (`server_cmd.txt` records the exact `docker run`), the router, records `net_baseline_s.txt` and `provenance.txt`,
   then runs `inference-endpoint benchmark from-config` in `wongcannan/mlperf-endpoints:v1.1`.
4. `scripts/finalize_point.sh <run_dir>` writes the submission folder (point.yaml, system files, server_configs/README.md);
   `scripts/verify_submission.py <runs_dir>` checks every gate. `scripts/full_runs_20261021.sh` chains C32–C384 (and the superseded 2x TP4 C512).

Server flags (C32–C384; C512 differs only as listed in step 3, with `--tensor-parallel-size 2`): `--tensor-parallel-size 4 --moe-backend aiter --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
--engram-config '{"cpu_offload":true}' --enable-prefix-caching --speculative-config '{"method":"dspark","num_speculative_tokens":5,...}'
--tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41`, env `VLLM_ROCM_USE_AITER=1
VLLM_ROCM_USE_AITER_MOE=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 OMP_NUM_THREADS=1` (breakable graphs + FULL_AND_PIECEWISE = vLLM's own ROCm default for this architecture: mixed prefill/decode steps run under graphs). No expert parallelism (see docs/reviewer_notes.md).
MD
echo "shared tree at $ROOT/shared:"; find "$ROOT/shared" -maxdepth 3 -type d | sed "s|$ROOT/||" | head -12; du -sh "$ROOT/shared" | cut -f1
