#!/usr/bin/env bash
# Build the Kimi K3 GB300 server image: TensorRT-LLM at the commit below on the NGC PyTorch base, then
# Dynamo with the Kimi K3 patches, the decode helpers and the package versions the results were measured with.
#
#   bash NVIDIA/src/kimi-k3/container/gb300/build.sh [image-tag]    (default kimi-k3-dynamo:gb300-local)
set -euo pipefail
trtllm_repo=https://github.com/NVIDIA/TensorRT-LLM.git
trtllm_branch=feat/k3_26.08
trtllm_commit=fcf876688469cdd5908488530b304346cfa036be
cuda_archs='100-real;103-real;107-real'
flashinfer_version=0.6.18.post1
cuda_python_version=13.4.4
cuda_core_version=1.2.2

if (( $# > 1 )); then echo "Usage: build.sh [image-tag]" >&2; exit 2; fi
image="${1:-kimi-k3-dynamo:gb300-local}"
if [[ "$(uname -m)" != aarch64 && "$(uname -m)" != arm64 ]]; then
  echo "Run this build on an ARM64 host" >&2; exit 1
fi
for command in git make docker; do command -v "$command" >/dev/null; done
git lfs version >/dev/null
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime_dir="$(cd -- "$script_dir/../../dynamo" && pwd)"
container=""
cleanup() {
  if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null || true; fi
}
trap cleanup EXIT

build_dir="$(mktemp -d "${TMPDIR:-/tmp}/kimi-k3-build.XXXXXX")"
trtllm="$build_dir/TensorRT-LLM"
printf 'Build sources: %s (TensorRT-LLM %s at %s)\n' "$build_dir" "$trtllm_branch" "$trtllm_commit"
git clone --branch "$trtllm_branch" --recurse-submodules "$trtllm_repo" "$trtllm"
git -C "$trtllm" checkout --detach "$trtllm_commit"
git -C "$trtllm" submodule update --init --recursive
git -C "$trtllm" lfs install --local
git -C "$trtllm" lfs pull
git -C "$trtllm" submodule foreach --recursive 'git lfs install --local && git lfs pull'

# docker/Makefile takes each of its `?=` settings (BASE_IMAGE, CUBLAS_VERSION, DOCKER_BUILD_ARGS, ...) from the
# environment when one is exported; leave them all out so that the image depends only on the TensorRT-LLM source.
makefile="$trtllm/docker/Makefile"
settings=()
while IFS= read -r setting; do settings+=("$setting"); done \
  < <(sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)[[:space:]]*?=.*/\1/p' "$makefile" | sort -u)
if (( ${#settings[@]} == 0 )); then
  echo "$makefile declares no ?= settings: update the environment guard of this script" >&2; exit 1
fi
make_env=()
# make's own variables would let the environment back in (MAKEFLAGS=-e lets it override every assignment).
for setting in "${settings[@]}" MAKEFLAGS GNUMAKEFLAGS MAKEFILES; do
  if [[ -n "${!setting+set}" ]]; then printf 'Ignoring %s from the environment (it would change the build)\n' "$setting"; fi
  make_env+=(-u "$setting")
done
base_image="kimi-k3-trtllm:build-$$"
env "${make_env[@]}" make -C "$trtllm/docker" release_build CUDA_ARCHS="'$cuda_archs'" IMAGE_WITH_TAG="$base_image"

base_entrypoint="$(docker inspect --format '{{json .Config.Entrypoint}}' "$base_image")"
container="$(docker create \
  --entrypoint /bin/bash \
  --mount "type=bind,src=$runtime_dir,dst=/runtime,readonly" \
  "$base_image" -c 'sleep infinity')"
docker start "$container" >/dev/null
docker exec -i "$container" /bin/bash <<'CONTAINER_BUILD'
set -euo pipefail
extract_wheel() {
  python3 - "$1" "$2" <<'PYWHEEL'
import sys, zipfile
from pathlib import Path
wheels = list(Path(sys.argv[1]).glob("ai_dynamo_runtime-*.whl"))
assert len(wheels) == 1, f"Expected one runtime wheel, found {wheels}"
with zipfile.ZipFile(wheels[0]) as archive:
    archive.extractall(sys.argv[2])
PYWHEEL
}
python3 -m pip install --index-url https://pypi.org/simple --no-deps \
  msgspec==0.21.1 httptools==0.8.0 \
  fla-core==0.5.2 flash-linear-attention==0.5.2
python3 -m pip install --index-url https://pypi.org/simple --no-deps --only-binary=:all: \
  ai-dynamo==1.6.0.dev20260918 ai-dynamo-runtime==1.6.0.dev20260918
apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl git build-essential protobuf-compiler pkg-config clang libssl-dev libjemalloc2
curl --fail --location https://static.rust-lang.org/rustup/dist/aarch64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init
chmod +x /tmp/rustup-init
/tmp/rustup-init -y --default-toolchain 1.96.1 --profile minimal
export PATH="/root/.cargo/bin:$PATH"
python3 -m pip install --index-url https://pypi.org/simple maturin
export CUDARC_CUDA_VERSION=13000 CARGO_BUILD_JOBS=8

mkdir -p /build/k3-dynamo
cd /build/k3-dynamo
git clone https://github.com/ai-dynamo/dynamo.git source
git -C source checkout a9792dbe2402d379232f0aa88eb647cddb78dcab
curl --fail --location https://static.crates.io/crates/dynamo-renderer/dynamo-renderer-5.2.0.crate -o renderer.crate
tar -xzf renderer.crate
curl --fail --location https://static.crates.io/crates/dynamo-tokenizers/dynamo-tokenizers-1.8.1.crate -o tokenizers.crate
echo "ed232a9d254149a4e2e14f0a7d77f59bd64161964c0ba55267beea3955650faa  tokenizers.crate" | sha256sum --check
tar -xzf tokenizers.crate
git apply --exclude='source/lib/runtime/src/pipeline/network/tcp/server.rs' /runtime/kimi-k3.patch

sed -i 's/version = "1.6.0"/version = "1.6.0-dev20260918"/g' source/Cargo.toml
sed -i 's/^\(version = "[^"]*\)"$/\1-dev20260918"/' \
  source/lib/bindings/{python,python/codegen,kvbm}/Cargo.toml \
  source/lib/kvbm-{common,engine,kernels,logical,physical}/Cargo.toml
sed -i -e 's/^\(version = "[^"]*\)"$/\1.dev20260918"/' \
  -e 's/ai-dynamo-runtime==1.6.0"/ai-dynamo-runtime==1.6.0.dev20260918"/' \
  source/pyproject.toml source/lib/{bindings/python,bindings/kvbm,gpu_memory_service}/pyproject.toml
cat >> source/lib/bindings/python/Cargo.toml <<'EOF'

[patch.crates-io]
dynamo-renderer = { path = "/build/k3-dynamo/dynamo-renderer-5.2.0" }
dynamo-tokenizers = { path = "/build/k3-dynamo/dynamo-tokenizers-1.8.1" }
EOF
sed -i '/^name = "\(dynamo-[^"]*\|kvbm-[^"]*\)"$/,/^\[\[package\]\]/{s/^version = "1.6.0"$/version = "1.6.0-dev20260918"/;}' \
  source/lib/bindings/python/Cargo.lock
sed -i '/^name = "dynamo-renderer"$/,/^\[\[package\]\]/{/^source =/d; /^checksum =/d;}' \
  source/lib/bindings/python/Cargo.lock
sed -i '/^name = "dynamo-tokenizers"$/,/^\[\[package\]\]/{/^source =/d; /^checksum =/d;}' \
  source/lib/bindings/python/Cargo.lock
# The tokenizer segment cache is exact for the backends it was checked against; stop if the lock moved past them
for pin in "fastokens 0.3.2" "basetenkenizer 0.2.8"; do
  set -- $pin
  v=$(awk -v n="name = \"$1\"" '$0==n {getline; print; exit}' source/lib/bindings/python/Cargo.lock | sed -E 's/^version = "(.*)"$/\1/')
  test "$v" = "$2" || { echo "Cargo.lock pins $1 ${v:-nothing}; the dynamo-tokenizers segment cache was checked against $1 $2" >&2; exit 1; }
done

cd /build/k3-dynamo/source/lib/bindings/python
maturin build --locked --release \
  --features kv-indexer,slot-tracker,select-service,mm-routing,aic-forward-pass,request-trace-s3 \
  --out /build/k3-dynamo/wheels
extract_wheel /build/k3-dynamo/wheels /opt/k3-dynamo/frontend

cd /build/k3-dynamo
git apply --include='source/lib/runtime/src/pipeline/network/tcp/server.rs' /runtime/kimi-k3.patch
cd source/lib/bindings/python
maturin build --locked --release \
  --features kv-indexer,slot-tracker,select-service,mm-routing,aic-forward-pass,request-trace-s3 \
  --out /build/k3-dynamo/wheels-backlog
extract_wheel /build/k3-dynamo/wheels-backlog /opt/k3-dynamo/frontend-backlog

mkdir -p /opt/k3-dynamo/helpers
cp /runtime/{dynamo_entry_v4.py,visible_eos_v4.py} /opt/k3-dynamo/helpers/
sha256sum /opt/k3-dynamo/{frontend,frontend-backlog}/dynamo/_core.abi3.so

FLASHINFER_METADATA_DIR=/root/.cache/flashinfer/cubins/2d6a5a029eefcc388ec0ceb87efb55d8bcce5c3c/fmha/trtllm-gen
FLASHINFER_METADATA_URL=https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local/2d6a5a029eefcc388ec0ceb87efb55d8bcce5c3c/fmha/trtllm-gen
mkdir -p "$FLASHINFER_METADATA_DIR/include"
curl --fail --location "$FLASHINFER_METADATA_URL/checksums.txt" -o "$FLASHINFER_METADATA_DIR/checksums.txt"
curl --fail --location "$FLASHINFER_METADATA_URL/include/flashInferMetaInfo.h" -o "$FLASHINFER_METADATA_DIR/include/flashInferMetaInfo.h"
(cd "$FLASHINFER_METADATA_DIR" && sha256sum --check <<'HASHES'
d79b5c51fc8597fac57dae0da4afa114fb2014575e4ec3df099ad856d97cabc3  checksums.txt
892b5a755dde041ec97eacd1ba2156643977cc8e34d882a108a7e45096c0fae4  include/flashInferMetaInfo.h
HASHES
)
CONTAINER_BUILD
docker exec -i -e FLASHINFER_VERSION="$flashinfer_version" "$container" /bin/bash <<'FLASHINFER_PIN'
set -euo pipefail
# TensorRT-LLM's requirements.txt leaves flashinfer-python unpinned; only nccl4py<0.4 keeps the wheel install on the 0.6
# series, so a new 0.6 release would silently change the image. Install the pinned version (a no-op when it is
# already there), then check that the trtllm-gen metadata fetched above is the one it reads.
python3 -m pip install --index-url https://pypi.org/simple "flashinfer-python==$FLASHINFER_VERSION"
python3 - <<'PYCHECK'
import importlib.metadata as metadata, os, pathlib, re
from packaging.version import Version
dist = metadata.distribution("flashinfer-python")
assert Version(dist.version) == Version(os.environ["FLASHINFER_VERSION"]), dist.version
source = pathlib.Path(dist.locate_file("flashinfer/artifacts.py")).read_text()
digests = set(re.findall(r'"([0-9a-f]{40})/fmha/trtllm-gen', source))
assert len(digests) == 1, f"expected one trtllm-gen artifact path in flashinfer/artifacts.py, found {digests}"
(digest,) = digests
header = pathlib.Path("/root/.cache/flashinfer/cubins", digest, "fmha/trtllm-gen/include/flashInferMetaInfo.h")
assert header.is_file(), f"flashinfer-python {dist.version} reads its trtllm-gen metadata from {header}, which is missing"
print(f"flashinfer-python {dist.version}: trtllm-gen metadata {digest} present")
PYCHECK
FLASHINFER_PIN
docker exec -i -e CUDA_PYTHON_VERSION="$cuda_python_version" -e CUDA_CORE_VERSION="$cuda_core_version" \
  "$container" /bin/bash <<'CUDA_PYTHON_PIN'
set -euo pipefail
# The base image's cuda-bindings has no locality-domain driver API, which tensorrt_llm/_torch/ugpu/die_local.py needs
# (without it die-local experts are silently off). cuda-python 13.4.x requires cuda-bindings of the same minor and
# cuda-core 1.2.x, so all three move together.
spec=("cuda-python==$CUDA_PYTHON_VERSION" "cuda-bindings==$CUDA_PYTHON_VERSION")
if [[ -n "$CUDA_CORE_VERSION" ]]; then spec+=("cuda-core==$CUDA_CORE_VERSION"); fi
python3 -m pip install --index-url https://pypi.org/simple "${spec[@]}"
python3 - <<'CUDA_CHECK'
import importlib.metadata as metadata, os
from packaging.version import Version
for name in ("cuda-python", "cuda-bindings"):
  assert Version(metadata.version(name)) == Version(os.environ["CUDA_PYTHON_VERSION"]), (name, metadata.version(name))
if os.environ["CUDA_CORE_VERSION"]:
  assert Version(metadata.version("cuda-core")) == Version(os.environ["CUDA_CORE_VERSION"]), metadata.version("cuda-core")
import cuda.bindings.driver as driver
assert hasattr(driver.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT"), "no locality-domain attribute"
assert hasattr(driver.CUmemLocationType, "CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN"), "no locality-domain location type"
localized = driver.CUmemLocation().localized
assert hasattr(localized, "deviceId") and hasattr(localized, "localityDomainId"), "no CUmemLocation.localized"
print(f"cuda-python {metadata.version('cuda-python')}: locality-domain driver API present")
CUDA_CHECK
# `pip check` already lists complaints about packages unrelated to CUDA (and exits 1 for them); fail on any complaint
# that names a CUDA or CUTLASS package.
complaints="$(python3 -m pip check 2>&1 || true)"
if grep -i -E 'cuda|cutlass' <<<"$complaints"; then
echo "pip check complains about the CUDA packages after the upgrade" >&2; exit 1
fi
CUDA_PYTHON_PIN
# The Rust toolchain and the Dynamo build tree are only needed to build the frontends.
docker exec -i "$container" /bin/bash <<'SLIM_IMAGE'
set -euo pipefail
rm -rf /build /root/.cargo /root/.rustup /root/.cache/pip /var/lib/apt/lists/* /tmp/*
# rustup-init appended `. "$HOME/.cargo/env"` to the shell profiles; that file is gone now.
for profile in /root/.profile /root/.bash_profile /root/.bashrc; do
if [[ -f "$profile" ]]; then sed -i '/\.cargo\/env/d' "$profile"; fi
done
SLIM_IMAGE
commit_args=(--change "ENTRYPOINT ${base_entrypoint:-[]}" --change 'ENV PYTHONNOUSERSITE=1' --change 'CMD ["/bin/bash"]')
# The NGC base sets CUTLASS_DSL_VERSION to the nvidia-cutlass-dsl it shipped; TensorRT-LLM replaces that package.
# Nothing reads the variable, and `docker commit` can set an ENV but not remove one, so make it true.
base_dsl="$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$container" | sed -n 's/^CUTLASS_DSL_VERSION=//p')"
if [[ -n "$base_dsl" ]]; then
  dsl_version="$(docker exec "$container" python3 -c 'import importlib.metadata as m; print(m.version("nvidia-cutlass-dsl"))')"
  if [[ "$base_dsl" != "$dsl_version" ]]; then
    commit_args+=(--change "ENV CUTLASS_DSL_VERSION=$dsl_version")
    printf 'Setting CUTLASS_DSL_VERSION=%s (the base image says %s)\n' "$dsl_version" "$base_dsl"
  fi
fi

docker commit "${commit_args[@]}" "$container" "$image"
printf 'Built %s. Frontend hashes are printed above.\n' "$image"
