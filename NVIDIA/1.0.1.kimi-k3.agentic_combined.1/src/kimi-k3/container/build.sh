#!/usr/bin/env bash
# Build the Kimi K3 ARM64 server image.
#
#   build.sh [image-tag]                    GB300 (default): TensorRT-LLM feat/k3_26.08 at the published commit
#   K3_SYSTEM=rubin build.sh [image-tag]    Rubin: CUDA architecture 107 only, flashinfer-python and CUDA Python pinned
#
# Both systems build TensorRT-LLM with its own `make -C docker release_build` (NGC PyTorch base) and then add the
# same Dynamo layer; they differ in the values of the `case` below and in the FlashInfer and CUDA Python pins and
# the cleanup that follow the layer.
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'USAGE'
Usage: [K3_SYSTEM=gb300|rubin] build.sh [image-tag]

  K3_SYSTEM             gb300 (default) or rubin
  image-tag             default kimi-k3-dynamo:local (gb300) or kimi-k3-dynamo:rubin-local (rubin)

TensorRT-LLM source (the default is cloned and checked out at the pinned commit):
  TRTLLM_REPO           git URL to clone
  TRTLLM_BRANCH         branch to clone
  TRTLLM_COMMIT         commit to build (with TRTLLM_SRC: the commit the checkout is at, any unambiguous name)
  BUILD_DIR             fresh directory for the clone (default: a new temporary directory)
  TRTLLM_SRC            build this existing checkout instead of cloning (Git LFS content and submodules in place,
                        no uncommitted changes unless TRTLLM_ALLOW_DIRTY=1; for a plain export without .git,
                        also set TRTLLM_COMMIT to the full commit it was exported from)
  TRTLLM_ALLOW_DIRTY    1: build a checkout with uncommitted changes; the image is stamped <commit>-dirty
  TRTLLM_RELEASE_IMAGE  skip the TensorRT-LLM build and add the Dynamo layer to this release image

Build and image:
  TRTLLM_CUDA_ARCHS     architectures of the TensorRT-LLM build, for example '107-real'
  K3_FLASHINFER_VERSION flashinfer-python version to install in the image (rubin: 0.6.18.post1;
                        gb300: none; an empty value turns the pin off)
  K3_CUDA_PYTHON_VERSION cuda-python and cuda-bindings version to install in the image (rubin: 13.4.4;
                        gb300: none, the base image's stays; an empty value turns the pin off)
  K3_CUDA_CORE_VERSION  cuda-core version installed with them (rubin: 1.2.2; cuda-python 13.4 needs cuda-core 1.2.x;
                        an empty value leaves the choice to pip)
USAGE
  exit 0
fi
if (( $# > 1 )); then echo "Expected at most one image tag" >&2; exit 2; fi
if [[ "$(uname -m)" != aarch64 && "$(uname -m)" != arm64 ]]; then
  echo "Run this build on an ARM64 host" >&2; exit 1
fi
system="${K3_SYSTEM:-gb300}"
system="${system,,}"
case "$system" in
  gb300)
    default_image=kimi-k3-dynamo:local
    default_repo=https://github.com/NVIDIA/TensorRT-LLM.git
    default_branch=feat/k3_26.08
    # The TensorRT-LLM commit of the published kimi-k3-dynamo:20261015 image, on feat/k3_26.08.
    default_commit=45c5ae4150e51df678b2435457ff39679e8fd8d6
    default_archs='100-real;103-real;107-real'
    default_flashinfer=""
    default_cuda_python=""
    default_cuda_core=""
    ;;
  rubin)
    default_image=kimi-k3-dynamo:rubin-local
    default_repo=https://github.com/NVIDIA/TensorRT-LLM.git
    default_branch=feat/k3_26.08
    # The code of the published kimi-k3-dynamo:20261024 image, on feat/k3_26.08. 
    default_commit=e8a5275c4f8a4070110096368339ce03ba3a2011
    default_archs='107-real'
    # The version every Rubin result was measured with; TensorRT-LLM's requirements.txt leaves it unpinned.
    default_flashinfer=0.6.18.post1
    # The base image's cuda-python 13.3.1 lacks the memory-locality-domain API that die-local expert weights need;
    # cuda-python 13.4 requires cuda-core 1.2.x.
    default_cuda_python=13.4.4
    default_cuda_core=1.2.2
    ;;
  *) echo "Unknown K3_SYSTEM '$system' (expected gb300 or rubin)" >&2; exit 2 ;;
esac
trtllm_src="${TRTLLM_SRC:-}"
trtllm_image="${TRTLLM_RELEASE_IMAGE:-}"
if [[ -n "$trtllm_src" && -n "$trtllm_image" ]]; then
  echo "Set only one of TRTLLM_SRC and TRTLLM_RELEASE_IMAGE" >&2; exit 2
fi
if [[ -n "$trtllm_image" ]]; then commands=(docker); else commands=(git make docker); fi
for command in "${commands[@]}"; do command -v "$command" >/dev/null; done
if [[ -z "$trtllm_src" && -z "$trtllm_image" ]]; then git lfs version >/dev/null; fi
ignored=()
if [[ -n "$trtllm_src" ]]; then
  for name in TRTLLM_REPO TRTLLM_BRANCH BUILD_DIR; do
    if [[ -n "${!name:-}" ]]; then ignored+=("$name"); fi
  done
  mode=TRTLLM_SRC
elif [[ -n "$trtllm_image" ]]; then
  for name in TRTLLM_REPO TRTLLM_BRANCH TRTLLM_COMMIT BUILD_DIR TRTLLM_CUDA_ARCHS TRTLLM_ALLOW_DIRTY; do
    if [[ -n "${!name:-}" ]]; then ignored+=("$name"); fi
  done
  mode=TRTLLM_RELEASE_IMAGE
fi
if (( ${#ignored[@]} )); then echo "Note: $mode is set, so ${ignored[*]} are ignored" >&2; fi
image="${1:-$default_image}"
trtllm_repo="${TRTLLM_REPO:-$default_repo}"
trtllm_branch="${TRTLLM_BRANCH:-$default_branch}"
trtllm_commit="${TRTLLM_COMMIT:-$default_commit}"
cuda_archs="${TRTLLM_CUDA_ARCHS:-$default_archs}"
flashinfer_version="${K3_FLASHINFER_VERSION-$default_flashinfer}"
cuda_python_version="${K3_CUDA_PYTHON_VERSION-$default_cuda_python}"
cuda_core_version="${K3_CUDA_CORE_VERSION-$default_cuda_core}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime_dir="$(cd -- "$script_dir/../dynamo" && pwd)"
container=""
cleanup() {
  if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null || true; fi
}
trap cleanup EXIT
if [[ -n "$trtllm_image" ]]; then
  base_image="$trtllm_image"
  printf 'Base image: %s (TensorRT-LLM build skipped)\n' "$base_image"
else
  make_args=()
  if [[ -n "$trtllm_src" ]]; then
    if [[ ! -d "$trtllm_src" ]]; then echo "TRTLLM_SRC $trtllm_src is not a directory" >&2; exit 1; fi
    trtllm="$(cd -P -- "$trtllm_src" && pwd -P)"
    if [[ ! -f "$trtllm/docker/Makefile" ]]; then
      echo "$trtllm is not a TensorRT-LLM checkout: docker/Makefile is missing" >&2; exit 1
    fi
    if [[ -e "$trtllm/.git" ]]; then
      head_commit="$(git -C "$trtllm" rev-parse HEAD)"
      if [[ -n "${TRTLLM_COMMIT:-}" ]]; then
        requested_commit="$(git -C "$trtllm" rev-parse --verify --quiet "${TRTLLM_COMMIT}^{commit}" || true)"
        if [[ "$requested_commit" != "$head_commit" ]]; then
          echo "TRTLLM_COMMIT $TRTLLM_COMMIT is not the HEAD of $trtllm ($head_commit)" >&2; exit 1
        fi
      fi
      trtllm_commit="$head_commit"
      # The Docker build context is the working tree, so an uncommitted change would be built under HEAD's name.
      if [[ -n "$(git -C "$trtllm" status --porcelain)" ]]; then
        if [[ "${TRTLLM_ALLOW_DIRTY:-}" != 1 ]]; then
          echo "$trtllm has uncommitted changes: commit them, or set TRTLLM_ALLOW_DIRTY=1 to build the working tree" >&2
          exit 1
        fi
        trtllm_commit="$head_commit-dirty"
      fi
    elif [[ -n "${TRTLLM_COMMIT:-}" ]]; then
      trtllm_commit="$TRTLLM_COMMIT"
    else
      echo "$trtllm has no .git: set TRTLLM_COMMIT to the commit it was exported from" >&2; exit 1
    fi
    # `git archive` and a checkout without `git lfs pull` leave 130-byte pointer files where the build needs content.
    lfs_pointers="$(find "$trtllm" -name .git -prune -o -type f -size -400c \
      -exec grep -l -x 'version https://git-lfs.github.com/spec/v1' {} + 2>/dev/null | head -n 5 || true)"
    if [[ -n "$lfs_pointers" ]]; then
      printf 'Git LFS pointers instead of content in %s, for example:\n%s\n' "$trtllm" "$lfs_pointers" >&2
      echo "Run git lfs pull in the checkout and in every submodule." >&2; exit 1
    fi
    if [[ -f "$trtllm/.gitmodules" ]]; then
      while IFS= read -r submodule; do
        if [[ -z "$(ls -A "$trtllm/$submodule" 2>/dev/null)" ]]; then
          echo "Submodule $submodule of $trtllm is empty: run git submodule update --init --recursive" >&2; exit 1
        fi
      done < <(sed -n 's/^[[:space:]]*path[[:space:]]*=[[:space:]]*//p' "$trtllm/.gitmodules")
    fi
    printf 'Build sources: %s (local TensorRT-LLM checkout at %s)\n' "$trtllm" "$trtllm_commit"
    make_args+=(GIT_COMMIT="$trtllm_commit")
  else
    build_dir="${BUILD_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/kimi-k3-build.XXXXXX")}"
    mkdir -p "$build_dir"
    trtllm="$build_dir/TensorRT-LLM"
    if [[ -e "$trtllm" ]]; then echo "Use a fresh BUILD_DIR: $trtllm already exists" >&2; exit 1; fi
    printf 'Build sources: %s (TensorRT-LLM %s at %s)\n' "$build_dir" "$trtllm_branch" "$trtllm_commit"
    git clone --branch "$trtllm_branch" --recurse-submodules "$trtllm_repo" "$trtllm"
    git -C "$trtllm" checkout --detach "$trtllm_commit"
    git -C "$trtllm" submodule update --init --recursive
    git -C "$trtllm" lfs install --local
    git -C "$trtllm" lfs pull
    git -C "$trtllm" submodule foreach --recursive 'git lfs install --local && git lfs pull'
  fi
  # docker/Makefile takes each of its `?=` settings (BASE_IMAGE, CUBLAS_VERSION, DOCKER_BUILD_ARGS, GITHUB_MIRROR, ...)
  # from the environment when one is exported. The Rubin build leaves them all out, so that the image depends only on
  # the TensorRT-LLM source.
  make_env=()
  if [[ "$system" == rubin ]]; then
    makefile="$trtllm/docker/Makefile"
    if [[ ! -f "$makefile" ]]; then echo "$makefile is missing" >&2; exit 1; fi
    settings=()
    while IFS= read -r setting; do settings+=("$setting"); done \
      < <(sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)[[:space:]]*?=.*/\1/p' "$makefile" | sort -u)
    if (( ${#settings[@]} == 0 )); then
      echo "$makefile declares no ?= settings: update the environment guard of this script" >&2; exit 1
    fi
    # make's own variables would let the environment back in (MAKEFLAGS=-e lets it override every assignment).
    for setting in "${settings[@]}" MAKEFLAGS GNUMAKEFLAGS MAKEFILES; do
      if [[ -n "${!setting+set}" ]]; then printf 'Ignoring %s from the environment (it would change the build)\n' "$setting"; fi
      make_env+=(-u "$setting")
    done
  fi
  base_image="kimi-k3-trtllm:build-$$"
  env ${make_env[@]+"${make_env[@]}"} make -C "$trtllm/docker" release_build \
    CUDA_ARCHS="'$cuda_archs'" IMAGE_WITH_TAG="$base_image" ${make_args[@]+"${make_args[@]}"}
fi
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
EOF
sed -i '/^name = "\(dynamo-[^"]*\|kvbm-[^"]*\)"$/,/^\[\[package\]\]/{s/^version = "1.6.0"$/version = "1.6.0-dev20260918"/;}' \
  source/lib/bindings/python/Cargo.lock
sed -i '/^name = "dynamo-renderer"$/,/^\[\[package\]\]/{/^source =/d; /^checksum =/d;}' \
  source/lib/bindings/python/Cargo.lock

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
if [[ -n "$flashinfer_version" ]]; then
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
fi
if [[ -n "$cuda_python_version" ]]; then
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
fi
if [[ "$system" == rubin ]]; then
  # The Rust toolchain and the Dynamo build tree are only needed to build the frontends; dropping them keeps several
  # GB out of the image (and out of every registry push and SquashFS import).
  docker exec -i "$container" /bin/bash <<'SLIM_IMAGE'
set -euo pipefail
rm -rf /build /root/.cargo /root/.rustup /root/.cache/pip /var/lib/apt/lists/* /tmp/*
# rustup-init appended `. "$HOME/.cargo/env"` to the shell profiles; that file is gone now.
for profile in /root/.profile /root/.bash_profile /root/.bashrc; do
  if [[ -f "$profile" ]]; then sed -i '/\.cargo\/env/d' "$profile"; fi
done
SLIM_IMAGE
fi
commit_args=(--change "ENTRYPOINT ${base_entrypoint:-[]}" --change 'ENV PYTHONNOUSERSITE=1' --change 'CMD ["/bin/bash"]')
if [[ "$system" == rubin ]]; then
  # The NGC base sets CUTLASS_DSL_VERSION to the nvidia-cutlass-dsl it shipped (4.6.2); TensorRT-LLM replaces that package.
  # Nothing reads the variable, and `docker commit` can set an ENV but not remove one, so make it true.
  base_dsl="$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$container" | sed -n 's/^CUTLASS_DSL_VERSION=//p')"
  if [[ -n "$base_dsl" ]]; then
    dsl_version="$(docker exec "$container" python3 -c 'import importlib.metadata as m; print(m.version("nvidia-cutlass-dsl"))')"
    if [[ "$base_dsl" != "$dsl_version" ]]; then
      commit_args+=(--change "ENV CUTLASS_DSL_VERSION=$dsl_version")
      printf 'Setting CUTLASS_DSL_VERSION=%s (the base image says %s)\n' "$dsl_version" "$base_dsl"
    fi
  fi
fi
docker commit "${commit_args[@]}" "$container" "$image"
printf 'Built %s. Frontend hashes are printed above.\n' "$image"
