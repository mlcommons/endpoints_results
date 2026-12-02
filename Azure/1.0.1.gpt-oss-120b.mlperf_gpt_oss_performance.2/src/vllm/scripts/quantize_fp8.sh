#!/usr/bin/env bash
# Quantize GPT-OSS-120B to a Quark w-fp8-a-fp8 checkpoint on 8x MI300X.
#
# Based on the MangoBoost MLPerf Inference v6.1 recipe (step 1a of
# closed/MangoBoost/results/8xMI300X_2xEPYC_9534/gpt-oss-120b/Offline/README.md),
# with one difference by default: attention (self_attn q/k/v/o) is quantized
# to fp8 too. The v6.1 checkpoint kept attention in bf16
# (EXCLUDE_LAYERS="*lm_head* *self_attn* *router*").
#
# Scheme: per-tensor static fp8_e4m3 weights + activations. Router and lm_head
# stay bf16.
#
# Calibration data: MLPerf Endpoints v1.0 (endpoints_rules.md §2.9.3) only
# permits PTQ that uses the published calibration set, so this calibrates on
# all 1024 pre-tokenized prompts (NUM_CALIB) in the MLPerf gpt-oss-120b
# calibration parquet, instead of the v6.1 recipe's 128 pileval samples.
# patch_quark_mlperf_calib.py swaps Quark's calibration dataloader for one that
# reads that parquet.
#
# If BASE or CALIB_PARQUET is missing, step 0 downloads it from the official
# MLCommons bucket (the same files and md5s that `mlcr get-ml-model-gpt-oss` /
# `get-dataset-mlperf-inference-gpt-oss` fetch with the r2-downloader), skipping
# the model's original/ and metal/ copies.
#
# Usage:
#   ./quantize_fp8.sh                                   # everything under DATA_DIR (default: ../data)
#   DATA_DIR=/big/disk ./quantize_fp8.sh
#   KV_CACHE_FP8=1 ./quantize_fp8.sh                    # also export calibrated fp8 KV-cache scales
#   EXCLUDE_LAYERS="*lm_head* *self_attn* *router*" OUT_DIR=... ./quantize_fp8.sh   # v6.1 layers
#   NUM_CALIB=256 ./quantize_fp8.sh                     # first 256 calibration prompts (~45 min)
#   GPU_IDS=0,1,2,3 ./quantize_fp8.sh                   # use only these GPUs
#
# Needs ~65 GB for the downloaded model, ~120 GB free under OUT_DIR's disk, and the
# GPUs it uses idle (a busy node can GPU-hang mid-calibration). Takes ~1.5 h with
# the default 1024 prompts.
set -euo pipefail

SETUPS=$(cd "$(dirname "$0")/.." && pwd)
DATA_DIR=${DATA_DIR:-$SETUPS/data}                            # downloads + output go here by default
BASE=${BASE:-$DATA_DIR/gpt-oss-120b}                          # original openai/gpt-oss-120b (MXFP4)
OUT_DIR=${OUT_DIR:-$DATA_DIR/gpt-oss-120b-w-fp8-a-fp8-attn-fp8}
QWORK=${QWORK:-$SETUPS/quant_work}                            # Quark source clone + generated run script
EXCLUDE_LAYERS=${EXCLUDE_LAYERS:-"*lm_head* *router*"}
KV_CACHE_FP8=${KV_CACHE_FP8:-0}
CALIB_PARQUET=${CALIB_PARQUET:-$DATA_DIR/calibration_unique_sampled1024.parquet}
NUM_CALIB=${NUM_CALIB:-1024}                                  # first N prompts of CALIB_PARQUET (1024 = all; ~5 s each)
# GPUs to shard the model across (--multi_gpu), e.g. "0,1,2,3". Empty = all.
# The bf16 model is ~240 GB, so 4 MI300X (192 GB each) are enough.
GPU_IDS=${GPU_IDS:-}
# Any ROCm + PyTorch image works (per the v6.1 recipe). The recipe's
# rocm/mlperf-inference:gptoss_vllm_v0.14.0_amd_dev is not on Docker Hub, so
# default to the vLLM image used for benchmarking: it ships amd-quark
# 0.12.post1 (torch 2.13, transformers 5.17).
IMAGE=${IMAGE:-vllm/vllm-openai-rocm:v0.31.0}
CONTAINER=gptoss-quant
LOG_DIR=$SETUPS/logs

TS=$(date +%Y%m%d_%H%M%S)
LOG=$LOG_DIR/quantize_fp8_$TS.log
OUT_PARENT=$(dirname "$OUT_DIR")
OUT_NAME=$(basename "$OUT_DIR")
mkdir -p "$QWORK" "$LOG_DIR" "$OUT_PARENT"

log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------------------------------------------------------------------------
# 0. Download the model and calibration set if missing
# ---------------------------------------------------------------------------
source "$SETUPS/scripts/mlc_download.sh"
fetch_gptoss_model "$BASE"
fetch_gptoss_data acc/calibration_unique_sampled1024.parquet "$CALIB_PARQUET"

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
if [[ ! -f "$BASE/config.json" ]]; then
  log "Base model not found at $BASE" >&2
  exit 1
fi
if [[ ! -f "$CALIB_PARQUET" ]]; then
  log "MLPerf calibration set not found at $CALIB_PARQUET (set CALIB_PARQUET)." >&2
  exit 1
fi
log "Calibration set: $CALIB_PARQUET (md5 $(md5sum "$CALIB_PARQUET" | cut -d' ' -f1))"
if [[ -e "$OUT_DIR" ]]; then
  log "$OUT_DIR already exists; remove it or set OUT_DIR to a new path." >&2
  exit 1
fi
if docker ps --format '{{.Names}}' | grep -qE '^(gpt-oss-vllm|gpt-oss-moe-tune)'; then
  log "vLLM or MoE-tuning containers are running; quantization needs all GPUs idle." >&2
  exit 1
fi
free_gb=$(df -BG --output=avail "$OUT_PARENT" | tail -1 | tr -dc '0-9')
if (( free_gb < 120 )); then
  log "Only ${free_gb} GB free under $OUT_PARENT; need ~120 GB." >&2
  exit 1
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  log "Removing existing container $CONTAINER"
  docker rm -f "$CONTAINER" > /dev/null
fi
trap 'docker rm -f "$CONTAINER" > /dev/null 2>&1 || true' EXIT

# ---------------------------------------------------------------------------
# 1. Quantization container
# ---------------------------------------------------------------------------
log "Starting $CONTAINER ($IMAGE)"
docker run -d --name "$CONTAINER" \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size=32g --security-opt seccomp=unconfined --cap-add=SYS_PTRACE \
  -v "$BASE":/model_src:ro -v "$OUT_PARENT":/out -v "$QWORK":/work \
  -v "$CALIB_PARQUET":/calib/calibration.parquet:ro -v "$SETUPS/scripts":/scripts:ro \
  -e MLPERF_CALIB_PARQUET=/calib/calibration.parquet \
  ${GPU_IDS:+-e HIP_VISIBLE_DEVICES=$GPU_IDS} \
  --entrypoint sleep "$IMAGE" infinity > /dev/null

# ---------------------------------------------------------------------------
# 2. AMD Quark 0.12 (exact pins from the v6.1 recipe: 0.10 breaks on torch>=2.9)
# ---------------------------------------------------------------------------
# Quark source (for the example quantize_quark.py) is the quant_work/Quark_012
# git submodule; check it out on the host if it is empty.
if [[ ! -f "$QWORK/Quark_012/examples/torch/language_modeling/llm_ptq/quantize_quark.py" ]]; then
  log "Checking out the Quark submodule"
  git -C "$SETUPS" submodule update --init quant_work/Quark_012 2>/dev/null ||
    git clone --depth 1 --branch release/0.12 https://github.com/amd/Quark.git "$QWORK/Quark_012"
fi

log "Installing Quark 0.12"
docker exec "$CONTAINER" bash -lc '
set -e
pip install --no-cache-dir --no-deps amd-quark==0.12.post1
pip install --no-cache-dir scipy onnx onnxslim zstandard'

# ---------------------------------------------------------------------------
# 3. Quantize
# ---------------------------------------------------------------------------
read -r -a exclude_arr <<< "$EXCLUDE_LAYERS"
exclude_args=$(printf ' "%s"' "${exclude_arr[@]}")
kv_args=""
if [[ "$KV_CACHE_FP8" == 1 ]]; then
  if ! docker exec "$CONTAINER" bash -lc 'cd /work/Quark_012/examples/torch/language_modeling/llm_ptq/ && python3 quantize_quark.py --help' | grep -q -- '--kv_cache_dtype'; then
    log "This Quark version has no --kv_cache_dtype option; rerun without KV_CACHE_FP8=1." >&2
    exit 1
  fi
  kv_args="--kv_cache_dtype fp8"
fi

cat > "$QWORK/run_quant_$TS.sh" <<EOF
#!/bin/bash
set -e
cd /work/Quark_012/examples/torch/language_modeling/llm_ptq/
python3 /scripts/patch_quark_mlperf_calib.py quantize_quark.py quantize_quark_mlperf_calib.py
python3 quantize_quark_mlperf_calib.py \\
  --model_dir /model_src \\
  --quant_scheme fp8 \\
  --exclude_layers${exclude_args} \\
  --num_calib_data $NUM_CALIB \\
  --multi_gpu --skip_evaluation \\
  --model_export hf_format \\
  ${kv_args} \\
  --output_dir /out/$OUT_NAME
EOF

log "Quantizing $BASE -> $OUT_DIR (exclude: $EXCLUDE_LAYERS, kv fp8: $KV_CACHE_FP8, calib prompts: $NUM_CALIB, GPUs: ${GPU_IDS:-all}); log: $LOG"
docker exec "$CONTAINER" bash /work/run_quant_$TS.sh 2>&1 | tee "$LOG"

# Quark runs as root in the container and writes the shards with mode 600;
# hand the checkpoint to the invoking user so it is readable outside docker.
docker exec "$CONTAINER" sh -c "chown -R $(id -u):$(id -g) /out/$OUT_NAME && chmod -R a+rX /out/$OUT_NAME"

# ---------------------------------------------------------------------------
# 4. Verify the exported checkpoint
# ---------------------------------------------------------------------------
log "Verifying $OUT_DIR"
python3 - "$OUT_DIR" "$EXCLUDE_LAYERS" <<'PY' 2>&1 | tee -a "$LOG"
import glob, json, sys
d, exclude_layers = sys.argv[1], sys.argv[2]
qc = json.load(open(f"{d}/config.json"))["quantization_config"]
g = qc.get("global_quant_config", {})
ex = qc.get("exclude", [])
w, a = g.get("weight", {}), g.get("input_tensors", {})
print("shards :", len(glob.glob(f"{d}/*.safetensors")))
print("weight :", w.get("dtype"), w.get("qscheme"), "| act:", a.get("dtype"), a.get("qscheme"),
      "| static act:", not a.get("is_dynamic"))
expect = {
    "experts": False,
    "self_attn": "self_attn" in exclude_layers,
    "router": "router" in exclude_layers,
    "lm_head": "lm_head" in exclude_layers,
}
ok = w.get("dtype") == a.get("dtype") == "fp8_e4m3" and not a.get("is_dynamic")
for name, want in expect.items():
    got = any(name in e for e in ex)
    ok &= got == want
    print(f"{name:9s} excluded: {got} (expect {want})")
print("kv_cache quant:", qc.get("kv_cache_group"), qc.get("kv_cache_post_rope"))
print("VERIFY", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
PY
du -sh "$OUT_DIR"
