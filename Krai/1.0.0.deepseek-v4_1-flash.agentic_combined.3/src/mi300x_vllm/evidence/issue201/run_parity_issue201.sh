#!/usr/bin/env bash
# GPU parity evidence for mlcommons/endpoints_submissions#201 (submission 73c4b6bc), on ONE GPU, in a fresh container of the
# frozen submission image itself (patches 002/004/007/005 baked in, NO overlays, nothing mounted over the image's code).
# The DeepSeek-V4.1-Flash snapshot dba1be0a40aa45a94ad051997016db3960a90277 is mounted read-only.
#
#   MODEL=<dba1be0 snapshot dir> ./run_parity_issue201.sh <gpu-index> <out_dir> [parity_issue201.py args]
#   e.g. ... 7 /tmp/p201 --tests t1,t2,t3 --layers all --t2-experts all      (the run reported in docs/numerical_equivalence.md)
#
# Shipped copy of microbench/run_parity_issue201.sh from the Krai workspace. The only changes are path resolution: the
# script is taken from this directory, MODEL is a variable, and the host's GPU-lock / VRAM-in-use guard is dropped. The
# docker command is the one that ran.
set -euo pipefail
GPU="${1:?gpu index}"; OUT="${2:?out dir}"; shift 2
MODEL="${MODEL:?set MODEL to the dba1be0 snapshot directory}"
HERE="$(cd "$(dirname "$0")" && pwd)"
IMG="krai/vllm-openai-rocm-dsv41:frozen-20261023-c1fd5fa09d8f"
mkdir -p "$OUT"
cp "$HERE/parity_issue201.py" "$OUT/"   # the exact script that produced the results
IMG_ID=$(docker image inspect --format '{{.Id}}' "$IMG")
echo "image=$IMG id=$IMG_ID gpu=$GPU out=$OUT args=$*" | tee "$OUT/run.meta"
docker run --rm --name "parity201-gpu$GPU" --privileged --device /dev/kfd --device /dev/dri \
  -e HIP_VISIBLE_DEVICES="$GPU" -e TRITON_CACHE_DIR=/tmp/tc -e IMAGE="$IMG@$IMG_ID" \
  -v "$OUT:/out" -v "$MODEL:/model:ro" --entrypoint bash "$IMG" -c \
  "python3 /out/parity_issue201.py --model /model --out /out $* 2>&1 | grep -v '^\[aiter\]'" | tee "$OUT/run.log"
