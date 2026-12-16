#!/usr/bin/env bash
# Launch one point of this line the way it was measured: nv-sflow (SFLOW_VERSION below) composes the point's
# gptoss_config.yaml, slurm_env.yaml and workflow.yaml into one batch script, which --submit submits.
#
#   point_<C>/run.sh --dry-run|--submit
#
# The launch files name storage and images by <...> placeholders. This script fills them from the environment:
#   RUN_ROOT            writable shared directory for run outputs
#   MODEL_DIR           openai/gpt-oss-120b @ b5c939de (model and tokenizer; MODEL_PATH in gptoss_config.yaml)
#   DRAFT_DIR           nvidia/gpt-oss-120b-Eagle3-long-context @ 633caf45 (speculative_model_dir of the engine YAMLs)
#   DATA_DIR            the gpt-oss data tree (v4/perf/perf_eval_ref.parquet, endpoint_accuracy/, hf_home/,
#                       harmony_cache_gptoss/)
#   ENGINE_IMAGE        the line's engine image (.sqsh or docker://), see the README's "Building the engine image"
#   CLIENT_IMAGE        the endpoints client d3c57f2
#   DYNAMO_IMAGE        nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.4.2 (etcd, NATS, frontends)
#   DYNAMO_OVERLAY_DIR  python/ with the ai-dynamo and ai-dynamo-runtime 1.4.2 wheels installed, and overlay-receipt.json
#   SLURM_ACCOUNT, SLURM_PARTITION
set -euo pipefail
usage() { echo "Usage: point_<C>/run.sh --dry-run|--submit" >&2; }
[[ $# -eq 2 ]] || { usage; exit 2; }
POINT_DIR=$(cd "$1" && pwd)
ACTION=$2
case "$ACTION" in --dry-run|--submit) ;; *) usage; exit 2 ;; esac
LINE_DIR=$(cd "$POINT_DIR/.." && pwd)
REPO_ROOT=$(git -C "$LINE_DIR" rev-parse --show-toplevel)
C=${POINT_DIR##*/point_}
SFLOW_VERSION=b8afb5b86b3f46d9fa771531990fc7afaefc69b9
SFLOW=${SFLOW:-sflow}
RUN_DIR=$(mktemp -d "${RUN_ROOT:?Set RUN_ROOT}/gptoss-gb300-x8-c${C}-XXXXXX")
OUT=$RUN_DIR/output/sflow
INPUTS=$OUT/inputs
mkdir -p "$INPUTS/dynamo" "$OUT/sflow_output"
# A point with a seeded MoE autotuner cache gets a writable copy (the engine writes back to it).
SEED_DIR=$RUN_DIR/autotuner-seed
mkdir -p "$SEED_DIR"
if [[ -f $POINT_DIR/moe-autotuner-cache.json ]]; then
  cp "$POINT_DIR/moe-autotuner-cache.json" "$SEED_DIR/autotuner-cache.json"
fi
export REPO_ROOT SEED_DIR
cp "$POINT_DIR"/*.yaml "$INPUTS/"
cp "$LINE_DIR"/tools/* "$INPUTS/"
cp -R "$LINE_DIR/dynamo/kit" "$INPUTS/dynamo/"
python3 - "$INPUTS" <<'PY'
import os, pathlib, re, sys
inputs = pathlib.Path(sys.argv[1])
fill = {"<inputs-dir>": str(inputs), "<run-output-dir>": str(inputs.parent), "<endpoints-repo>": os.environ["REPO_ROOT"],
        "<gpt-oss-120b-checkpoint-dir>": "MODEL_DIR", "<gpt-oss-120b-Eagle3-long-context-633caf45>": "DRAFT_DIR",
        "<gpt-oss-data-dir>": "DATA_DIR", "<endpoints-client-image-d3c57f2>": "CLIENT_IMAGE",
        "<dynamo-runtime-image-1.4.2>": "DYNAMO_IMAGE", "<dynamo-1.4.2-overlay-dir>": "DYNAMO_OVERLAY_DIR",
        "<slurm-account>": "SLURM_ACCOUNT", "<slurm-partition>": "SLURM_PARTITION",
        "<gptoss-trtllm-gb300-engine-image>": "ENGINE_IMAGE", "<autotuner-seed-dir>": os.environ["SEED_DIR"]}
for f in [x for x in inputs.rglob("*") if x.is_file()]:
    t = f.read_text()
    for ph, v in fill.items():
        if ph in t:
            if not v.startswith("/") and v not in os.environ:
                sys.exit(f"{f.name} needs {v} (for {ph})")
            t = t.replace(ph, v if v.startswith("/") else os.environ[v])
    left = re.findall(r"<[a-z0-9][a-z0-9.-]*-(?:dir|image|repo|account|partition)(?:-[a-z0-9.]+)?>", t)
    if left:
        sys.exit(f"{f.name}: unfilled {sorted(set(left))}")
    f.write_text(t)
PY
SLURM_TIME=$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["variables"]["SLURM_TIME"]["value"])' "$INPUTS/slurm_env.yaml")
SEGMENT=$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["variables"]["SEGMENT"]["value"])' "$INPUTS/slurm_env.yaml")
"$SFLOW" batch -f "$INPUTS/gptoss_config.yaml" -f "$INPUTS/slurm_env.yaml" -f "$INPUTS/workflow.yaml" \
  --nodes=2 --gpus-per-node=4 --partition="$SLURM_PARTITION" --account="$SLURM_ACCOUNT" --time="$SLURM_TIME" \
  --job-name="gptoss-gb300-x8-c${C}" --sflow-version="$SFLOW_VERSION" --workspace-dir="$REPO_ROOT" \
  --output-dir="$OUT/sflow_output" --sbatch-output="$OUT/sflow_output/%j-sflow-submit.out" \
  --sbatch-error="$OUT/sflow_output/%j-sflow-submit.err" --sbatch-extra-args="--segment=$SEGMENT" \
  --sbatch-extra-args=--exclusive --sbatch-path="$OUT/sbatch.sh" > "$OUT/render.log" 2>&1 || { cat "$OUT/render.log"; exit 1; }
bash -n "$OUT/sbatch.sh"
echo "run_dir=$RUN_DIR"
if [[ $ACTION == --submit ]]; then sbatch --parsable "$OUT/sbatch.sh"; fi
