#!/bin/bash
# Build the two vLLM v0.32.0 serving images of the DSv4.1F Endpoints submission, on a node with docker
# (HPE: srun --jobid=<job> --overlap -N1 -n1 bash src/benchmarking/docker/build_v032_images.sh):
#   stock      vllm_server.dockerfile on vllm/vllm-openai:v0.32.0 (+ Nsight Systems CLI, + the vLLM source)
#   optimised  vllm_server_patched.dockerfile on the stock image, with patches/v0.32.0/*.patch
#              (the custom patch: DSA indexer kernels; DSpark scheduler-budget change)
# Then checks what each image carries, saves both to the shared docker_cache (docker_pull_w_cache.sh), and writes
# a manifest (image ids, patch checksums, file checksums) to $OUT. Nothing is pushed to a registry.
set -euo pipefail
cd "$(dirname "$0")/../../.."            # the gentic checkout
D=src/benchmarking/docker
V032_COMMIT=5df63a7203cdb9328d824a27b682e77c7b9928be   # vLLM v0.32.0 (common/platforms.py, pin v0.32.0)
STOCK=${STOCK:-wongcannan/vllm-v0.32.0-nsys-withsrc:v1.0}
OPT=${OPT:-wongcannan/vllm-v0.32.0-patched-nsys-withsrc:v1.0}
OUT=${OUT:-logs/v032_images_$(date +%m%d)}
mkdir -p "$OUT"
mark() { echo "$1 $(date -Is)" | tee -a "$OUT/timeline.txt"; }
trap 'mark "BUILD_EXIT rc=$?"' EXIT
mark "BUILD_START host=$(hostname) job=${SLURM_JOB_ID:-none} gentic=$(git rev-parse --short HEAD)"

bash src/benchmarking/scripts/docker_pull_w_cache.sh vllm/vllm-openai:v0.32.0 > "$OUT/pull_base.log" 2>&1
mark "BASE_LOADED"

docker build -f "$D/vllm_server.dockerfile" --build-arg VLLM_BASE_TAG=v0.32.0 --build-arg VLLM_COMMIT=$V032_COMMIT \
    -t "$STOCK" "$D" > "$OUT/build_stock.log" 2>&1
mark "STOCK_BUILT $STOCK"
docker build -f "$D/vllm_server_patched.dockerfile" --build-arg BASE_IMAGE="$STOCK" --build-arg PATCH_DIR=patches/v0.32.0 \
    -t "$OPT" "$D" > "$OUT/build_patched.log" 2>&1
mark "PATCHED_BUILT $OPT"

# What each image carries: the vLLM version; the patched files (stock = v0.32.0's, optimised = after the patches);
# the DSv4.1 encoder, which no patch may change (rules: input token ids must match the reference)
site=/usr/local/lib/python3.12/dist-packages
files="vllm/model_executor/kernels/attention/dsa/candidate_blocks.py vllm/config/speculative.py vllm/config/vllm.py vllm/tokenizers/deepseek_v41_encoding.py"
probe() {
    docker run --rm --entrypoint bash "$1" -c "
        python3 -c 'import vllm, sysconfig; print(\"vllm\", vllm.__version__, sysconfig.get_path(\"platlib\"))'
        cd $site && sha256sum $files
        git -C /vllm-workspace/vllm rev-parse HEAD; git -C /vllm-workspace/vllm status --short"
}
{
    echo "# v0.32.0 images, built $(date -Is) on $(hostname), gentic $(git rev-parse HEAD)"
    for img in "$STOCK" "$OPT"; do echo "## $img $(docker image inspect --format '{{.Id}}' "$img")"; probe "$img"; done
    echo "## patches"; (cd "$D/patches/v0.32.0" && sha256sum *.patch)
} > "$OUT/manifest.txt" 2>&1
sum() { grep -A6 "^## $1 " "$OUT/manifest.txt" | awk -v f="$2" '$2 == f {print $1}'; }
for f in vllm/tokenizers/deepseek_v41_encoding.py; do
    [ "$(sum "$STOCK" $f)" = "$(sum "$OPT" $f)" ] || { mark "FAIL $f differs between the images"; exit 1; }
done
for f in vllm/model_executor/kernels/attention/dsa/candidate_blocks.py vllm/config/vllm.py; do
    [ "$(sum "$STOCK" $f)" != "$(sum "$OPT" $f)" ] || { mark "FAIL $f is unchanged in the patched image"; exit 1; }
done
mark "IMAGES_CHECKED"

for img in "$STOCK" "$OPT"; do
    bash src/benchmarking/scripts/docker_pull_w_cache.sh "$img" > "$OUT/cache_$(tr '/:' '__' <<< "$img").log" 2>&1
done
mark "CACHED"
