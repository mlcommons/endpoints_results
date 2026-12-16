# Full vLLM + Dynamo recipe for Qwen on GB300 (sm_103) and Rubin (sm_107); one ARM64 image per system pin.
# Source/context: https://github.com/CentML/vllm checked out at the commit passed as --build-arg VLLM_BUILD_COMMIT
# (required, no default). The system pins are in dependencies.json: VR-NVL72 builds VR_NVL72_VLLM_COMMIT on
# mlperf-end-multiturn-v1.0-qwen-union, GB300 builds VLLM_COMMIT on mlperf-end-multiturn-v1.0-qwen-latest. Source fixes
# are carried by those branches; no vLLM overlay.
# Derived from YibaiMeng/vllm 6ca2b23e's docker/Dockerfile (Apache-2.0).
# Changes: unified build defaults, public NGC / PyTorch base images, CUDA dev tools taken from the NGC base when it
# already ships them, unavailable cuobjdump package omitted, rootless APT configuration, bounded package reads,
# FlashInfer sm_107 sources, and the final Dynamo stage. The K=64 MXFP8 tactics and the pinned autotune file are vLLM
# features of the branch (VLLM_FLASHINFER_MXFP8_K64, VLLM_FLASHINFER_AUTOTUNE_FILE).
# See ../BUILD.md.
# Override VLLM_IMAGE with an existing immutable image to skip compilation.
ARG VLLM_IMAGE=vllm-openai
ARG max_jobs=24

# The vLLM Dockerfile is used to construct vLLM image that can be directly used
# to run the OpenAI compatible server.

# Please update any changes made here to
# docs/contributing/dockerfile/dockerfile.md and
# docs/assets/contributing/dockerfile-stages-dependency.png

# =============================================================================
# VERSION MANAGEMENT
# =============================================================================
# ARG defaults in this Dockerfile are the source of truth for pinned versions.
# docker/versions.json is auto-generated for use with docker buildx bake.
#
# When updating versions:
# 1. Edit the ARG defaults below
# 2. Run: python tools/generate_versions_json.py
#
# To query versions programmatically:
#   jq -r '.variable.CUDA_VERSION.default' docker/versions.json
#
# To build with bake:
#   docker buildx bake -f docker/docker-bake.hcl -f docker/versions.json
# =============================================================================

ARG CUDA_VERSION=13.4.1
ARG PYTHON_VERSION=3.12
ARG UBUNTU_VERSION=24.04
ARG INSTALL_RUBIN_PRERELEASE=true
ARG TRITON_INSTALL_FROM_SOURCE_REPO=https://github.com/triton-lang/triton.git
ARG TRITON_INSTALL_FROM_SOURCE_REVISION=3f6e41132b5edf639bfb872ad73d4688765e08b8
# DeepEPv2 requires NCCL >= 2.30.4 (GIN backend).
# This version is used for CUDA 12+ builds to keep the DeepEP build and
# runtime NCCL versions compatible.
ARG NCCL_VERSION=2.30.7

# By parameterizing the base images, we allow third-party to use their own
# base images. One use case is hermetic builds with base images stored in
# private registries that use a different repository naming conventions.
#
# Example:
# docker build --build-arg BUILD_BASE_IMAGE=registry.acme.org/mirror/pytorch/manylinux2_28-builder:cuda13.0

# Public NGC CUDA 13.4 devel base (Ubuntu 24.04, amd64 + arm64): nvcc for the compile stages. The build stages
# install their system packages with apt on Ubuntu bases and dnf on manylinux bases, and take Python 3.12 from uv when
# the base has no /opt/python manylinux interpreter. The wheels then need glibc >= 2.39, which the runtime base has.
ARG BUILD_BASE_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4-devel-ubuntu24.04@sha256:5a78f43c0ced5796f7cfa1e52277d035f96610d0513c42e9c1eaac6a2a3f4af2
# Public NGC CUDA DL base (CUDA 13.4.1, amd64 + arm64). Its "runtime" flavour already ships nvcc/ptxas/cicc, the cudart
# and CCCL headers and nvrtc.h, which runtime JIT (FlashInfer, the GDN CUDA extensions) needs; it has no CUDA apt
# repository, so the CUDA dev-tool step below only installs what is missing.
ARG FINAL_BASE_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4-runtime-ubuntu24.04@sha256:9452535d44ed0c9abebcf81a1dd8f761e66dd0d6a2d275d153e65fed6a735b37
# Source of the CUDA dev headers the runtime base lacks (cuRAND, cuBLAS): the devel flavour of FINAL_BASE_IMAGE, same
# CUDA 13.4.1 and library versions (cuBLAS 13.8.0.4, cuRAND 10.4.4.49). Only headers are copied, never libraries.
ARG CUDA_DEV_FILES_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4-devel-ubuntu24.04@sha256:5a78f43c0ced5796f7cfa1e52277d035f96610d0513c42e9c1eaac6a2a3f4af2

# By parameterizing the Deadsnakes repository URL, we allow third-party to use
# their own mirror. When doing so, we don't benefit from the transparent
# installation of the GPG key of the PPA, as done by add-apt-repository, so we
# also need a URL for the GPG key.
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL

# The PyPA get-pip.py script is a self contained script+zip file, that provides
# both the installer script and the pip base85-encoded zip archive. This allows
# bootstrapping pip in environment where a distribution package does not exist.
#
# By parameterizing the URL for get-pip.py installation script, we allow
# third-party to use their own copy of the script stored in a private mirror.
# We set the default value to the PyPA owned get-pip.py script.
#
# Reference: https://pip.pypa.io/en/stable/installation/#get-pip-py
ARG GET_PIP_URL="https://bootstrap.pypa.io/get-pip.py"

# PIP supports fetching the packages from custom indexes, allowing third-party
# to host the packages in private mirrors. The PIP_INDEX_URL and
# PIP_EXTRA_INDEX_URL are standard PIP environment variables to override the
# default indexes. By letting them empty by default, PIP will use its default
# indexes if the build process doesn't override the indexes.
#
# Uv uses different variables. We set them by default to the same values as
# PIP, but they can be overridden.
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG UV_INDEX_URL=${PIP_INDEX_URL}
ARG UV_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}

# PyTorch provides its own indexes for standard and nightly builds
ARG PYTORCH_CUDA_INDEX_BASE_URL=https://download.pytorch.org/whl

# PIP supports multiple authentication schemes, including keyring
# By parameterizing the PIP_KEYRING_PROVIDER variable and setting it to
# disabled by default, we allow third-party to use keyring authentication for
# their private Python indexes, while not changing the default behavior which
# is no authentication.
#
# Reference: https://pip.pypa.io/en/stable/topics/authentication/#keyring-support
ARG PIP_KEYRING_PROVIDER=disabled
ARG UV_KEYRING_PROVIDER=${PIP_KEYRING_PROVIDER}

# Flag enables built-in KV-connector dependency libs into docker images
ARG INSTALL_KV_CONNECTORS=false

#################### SOURCE COMMIT CHECK ####################
# Fail at the start of a compile, not hours later in qwen-unified, when no deliberate source commit was given. The
# build context must be vLLM at this commit; it is stamped into the image and every point's server.sh checks it.
FROM ${BUILD_BASE_IMAGE} AS vllm-build-commit
ARG VLLM_BUILD_COMMIT
RUN printf '%s' "${VLLM_BUILD_COMMIT:-}" | grep -Eqx '[0-9a-f]{40}' \
    || { echo "Pass --build-arg VLLM_BUILD_COMMIT=<40-hex vLLM commit of the build context>; got '${VLLM_BUILD_COMMIT:-}'" >&2; exit 1; }; \
    : > /vllm-build-commit-checked

#################### BASE BUILD IMAGE ####################
# prepare basic build environment
FROM ${BUILD_BASE_IMAGE} AS base
# Depend on the commit check; the empty marker keeps this layer's cache independent of the commit.
COPY --from=vllm-build-commit /vllm-build-commit-checked /tmp/vllm-build-commit-checked

ARG TARGETPLATFORM
ARG INSTALL_RUBIN_PRERELEASE
ARG CUDA_VERSION
ARG PYTHON_VERSION
ARG USE_SCCACHE
ARG SCCACHE_DOWNLOAD_URL
ARG SCCACHE_ENDPOINT
ARG SCCACHE_BUCKET_NAME=vllm-build-sccache
ARG SCCACHE_REGION_NAME=us-west-2
ARG SCCACHE_S3_NO_CREDENTIALS=0

# Environment for uv
# Declared BEFORE the installer + `uv venv` invocations below so the uv
# binary, managed Python, download cache, and /opt/venv all land under
# /opt/uv instead of /root/.local/. Without this, the venv created at
# build time hardlinks back to /root/.local/share/uv/python and
# descendants of this stage (`build`, `dev`, `csrc-build`,
# `extensions-build`) inherit a root-owned, non-root-unreadable layout.
# See #15174, #15359, #31959. Child stages inherit these via Dockerfile
# `ENV` unless they override them explicitly.
# Bound stalled wheel metadata reads so uv can retry or stream the wheel.
ENV UV_HTTP_TIMEOUT=60
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache
ENV UV_INSTALL_DIR=/opt/uv/bin
ENV PATH="/opt/venv/bin:/opt/uv/bin:$PATH"
ENV VIRTUAL_ENV="/opt/venv"

# Install system dependencies including build tools: dnf on the PyTorch manylinux image (EPEL provides ccache),
# apt on Ubuntu bases such as nvcr.io/nvidia/cuda-dl-base.
# qwen_pkgs <dnf packages> -- <apt packages> is defined here for the later stages too.
# Rootless BuildKit (AIHub maps only gid 0): apt's _apt sandbox user cannot setgid, so apt runs its methods as root
# in every Ubuntu stage, as the runtime stage does (99rootless). Stages built FROM base inherit the setting.
RUN if [ -d /etc/apt/apt.conf.d ]; then echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99rootless; fi \
    && printf '%s\n' '#!/bin/sh' 'set -e' \
        'dnf_pkgs=""; apt_pkgs=""; side=dnf' \
        'for p in "$@"; do if [ "$p" = "--" ]; then side=apt; elif [ $side = dnf ]; then dnf_pkgs="$dnf_pkgs $p"; else apt_pkgs="$apt_pkgs $p"; fi; done' \
        'if command -v dnf >/dev/null 2>&1; then dnf install -y --setopt=install_weak_deps=False $dnf_pkgs && dnf clean all && rm -rf /var/cache/dnf;' \
        'else export DEBIAN_FRONTEND=noninteractive; apt-get update -y && apt-get install -y --no-install-recommends $apt_pkgs && rm -rf /var/lib/apt/lists/*; fi' \
        > /usr/local/bin/qwen_pkgs \
    && chmod 0755 /usr/local/bin/qwen_pkgs \
    && qwen_pkgs ccache git curl sudo elfutils-devel rdma-core-devel \
        -- ccache git curl sudo ca-certificates libelf-dev libdw-dev rdma-core libibverbs-dev librdmacm-dev \
           build-essential pkg-config xz-utils patch

# Install sccache once in base so Rust and CMake/CUDA build stages share the
# same binary and remote cache configuration.
RUN if [ "$USE_SCCACHE" = "1" ]; then \
        echo "Installing sccache..." \
        && case "${TARGETPLATFORM}" in \
          linux/arm64) SCCACHE_ARCH="aarch64" ;; \
          linux/amd64) SCCACHE_ARCH="x86_64" ;; \
          *) echo "Unsupported TARGETPLATFORM for sccache: ${TARGETPLATFORM}" >&2; exit 1 ;; \
        esac \
        && export SCCACHE_DOWNLOAD_URL="${SCCACHE_DOWNLOAD_URL:-https://github.com/mozilla/sccache/releases/download/v0.8.1/sccache-v0.8.1-${SCCACHE_ARCH}-unknown-linux-musl.tar.gz}" \
        && curl -L -o sccache.tar.gz ${SCCACHE_DOWNLOAD_URL} \
        && tar -xzf sccache.tar.gz \
        && sudo mv sccache-v0.8.1-${SCCACHE_ARCH}-unknown-linux-musl/sccache /usr/bin/sccache \
        && rm -rf sccache.tar.gz sccache-v0.8.1-${SCCACHE_ARCH}-unknown-linux-musl; \
    fi

ENV SCCACHE_BUCKET=${USE_SCCACHE:+${SCCACHE_BUCKET_NAME}}
ENV SCCACHE_REGION=${USE_SCCACHE:+${SCCACHE_REGION_NAME}}
ENV SCCACHE_S3_NO_CREDENTIALS=${USE_SCCACHE:+${SCCACHE_S3_NO_CREDENTIALS}}
ENV SCCACHE_IDLE_TIMEOUT=${USE_SCCACHE:+0}

# Install uv and bootstrap /opt/venv from the Python interpreter included in
# the manylinux image, or from a uv-managed CPython on other bases.
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" "${UV_INSTALL_DIR}" \
    && chmod -R a+rX /opt/uv \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    # `--seed` installs pip/setuptools/wheel into the venv so `python3 -m
    # pip` works regardless of how uv happens to link the venv back to the
    # managed Python install (which, at a non-default UV_PYTHON_INSTALL_DIR,
    # doesn't always expose ensurepip via the default venv layout).
    && PYV_NODOT=$(echo ${PYTHON_VERSION} | tr -d '.') \
    && MANYLINUX_PY=/opt/python/cp${PYV_NODOT}-cp${PYV_NODOT}/bin/python${PYTHON_VERSION} \
    && if [ ! -x "$MANYLINUX_PY" ]; then \
        uv python install "${PYTHON_VERSION}" \
        && MANYLINUX_PY=$(uv python find --managed-python "${PYTHON_VERSION}"); \
    fi \
    && uv venv --seed /opt/venv --python "$MANYLINUX_PY" \
    && rm -f /usr/bin/python3 /usr/bin/python3-config /usr/bin/pip \
    && ln -sf /opt/venv/bin/python3 /usr/bin/python3 \
    && ln -sf /opt/venv/bin/python3-config /usr/bin/python3-config \
    && ln -sf /opt/venv/bin/pip /usr/bin/pip \
    && python3 --version && python3 -m pip --version

# UV_LINK_MODE=copy applies to subsequent `uv pip install` RUNs (avoids
# hardlink failures with BuildKit cache mounts); it must not be set during
# `uv venv` above, which relies on hardlinking /opt/venv back to the
# managed Python source so ensurepip / `python3 -m pip` still resolve.
ENV UV_LINK_MODE=copy

# Verify GCC version
RUN gcc --version

# Enable CUDA forward compatibility by setting '-e VLLM_ENABLE_CUDA_COMPATIBILITY=1'
# Only needed for datacenter/professional GPUs with older drivers.
# See: https://docs.nvidia.com/deploy/cuda-compatibility/
ENV VLLM_ENABLE_CUDA_COMPATIBILITY=0

# ============================================================
# SLOW-CHANGING DEPENDENCIES BELOW
# These are the expensive layers that we want to cache
# ============================================================

# Install PyTorch and core CUDA dependencies
# This is ~2GB and rarely changes
ARG PYTORCH_CUDA_INDEX_BASE_URL

WORKDIR /workspace

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install build and runtime dependencies, including PyTorch
# Check whether to install torch nightly instead of release for this build
COPY requirements/common.txt requirements/common.txt
COPY requirements/cuda.txt requirements/cuda.txt
COPY use_existing_torch.py use_existing_torch.py
COPY pyproject.toml pyproject.toml
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements,target=/tmp/vllm-requirements,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ] && \
        [ ! -f /tmp/vllm-requirements/rubin-prerelease.txt ]; then \
        echo "INSTALL_RUBIN_PRERELEASE=true requires requirements/rubin-prerelease.txt" >&2; \
        exit 1; \
    fi \
    && if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' requirements/cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' requirements/cuda.txt; \
    fi \
    && if [ "$(uname -m)" = "aarch64" ]; then \
        # The manylinux 2_28 (glibc 2.28) aarch64 builder cannot use
        # tilelang's manylinux_2_34 wheel, so tilelang builds from sdist.
        # Cython 3.3 rejects tilelang's hardcoded Py_LIMITED_API=3.8.
        printf 'cython<3.3\n' > /tmp/build-constraints.txt \
        && export UV_BUILD_CONSTRAINT=/tmp/build-constraints.txt; \
    fi \
    && if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing Rubin prerelease requirements..." \
        && /opt/venv/bin/python3 use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 \
            -c /tmp/vllm-requirements/rubin-torch-arm64-py312.lock \
            -r /tmp/vllm-requirements/rubin-prerelease.txt \
        && uv pip install --python /opt/venv/bin/python3 \
            -r requirements/cuda.txt \
        && uv pip install --python /opt/venv/bin/python3 \
            -c /tmp/vllm-requirements/rubin-torch-arm64-py312.lock \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing torch nightly..." \
        && uv pip install --python /opt/venv/bin/python3 torch torchaudio torchvision --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && echo "Installing other requirements..." \
        && /opt/venv/bin/python3 use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        uv pip install --python /opt/venv/bin/python3 -r requirements/cuda.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi

# CUDA 13.4 Rubin images need a compatibility link for the prerelease
# PyTorch wheel's libcurand.so.11 dependency. CUDA 13.5 must use its native
# libcurand.so.11 instead.
RUN if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        CUDA_MAJOR_MINOR=$(echo "${CUDA_VERSION}" | cut -d. -f1,2) \
        && if [ "${CUDA_MAJOR_MINOR}" = "13.4" ]; then \
            CURAND_LIBRARY=$(find -H /usr/local/cuda /usr/lib -name libcurand.so.10 \
                -print -quit) \
            && test -n "${CURAND_LIBRARY}" \
            && ln -sf "${CURAND_LIBRARY}" \
                /usr/local/cuda/lib64/libcurand.so.11; \
        elif [ "${CUDA_MAJOR_MINOR}" = "13.5" ]; then \
            CURAND_LIBRARY=$(find -H /usr/local/cuda /usr/lib -name libcurand.so.11 \
                -print -quit) \
            && test -n "${CURAND_LIBRARY}" \
            && ! readlink -f "${CURAND_LIBRARY}" | grep -q 'libcurand\.so\.10'; \
        else \
            echo "Unsupported Rubin CUDA version: ${CUDA_MAJOR_MINOR}" >&2; \
            exit 1; \
        fi \
        && printf '%s\n' \
            /opt/venv/lib \
            "/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvpl/lib" \
            > /etc/ld.so.conf.d/vllm-rubin-python.conf \
        && ldconfig; \
    fi

# Track PyTorch lib versions used during build and match in downstream instances.
# We do this for both nightly and release so we can strip dependencies/*.txt as needed.
# Otherwise library dependencies can upgrade/downgrade torch incorrectly.
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip list --format=freeze | grep -i "^torch=\|^torchvision=\|^torchaudio=" > torch_lib_versions.txt \
    && TORCH_LIB_VERSIONS=$(cat torch_lib_versions.txt | xargs) \
    && echo "Installed torch libs: ${TORCH_LIB_VERSIONS}"

# CUDA arch list used by torch. Keep this explicit so GPU-less container builds
# do not depend on PyTorch's changing common-architecture fallback.
# From versions.json: .torch.cuda_arch_list
# Do not add +PTX here: vLLM filters torch's top-level PTX flag when it
# converts global gencode flags into per-kernel arch lists. If a specific
# kernel needs PTX, add +PTX to that kernel's CMake arch list instead.
ARG torch_cuda_arch_list='10.0 10.3 10.7f'
ENV TORCH_CUDA_ARCH_LIST=${torch_cuda_arch_list}
#################### BUILD BASE IMAGE ####################

#################### RUST BUILD IMAGE ####################
# Build the Rust frontend (`vllm-rs`) in a dedicated stage so the main wheel
# build stage doesn't need the rust toolchain or the rust source.
# This stage reuses the Python environment from base and runs in parallel with
# csrc-build/extensions-build.
FROM base AS rust-build-cache
ARG USE_SCCACHE
ARG SCCACHE_ENDPOINT

# Install native tools needed only for Rust builds.
RUN qwen_pkgs make perl-core -- make perl

WORKDIR /workspace

COPY requirements/build/rust.txt requirements/build/rust.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --python /opt/venv/bin/python3 -r requirements/build/rust.txt

# Copy only the Rust build inputs; build_rust.sh publishes artifacts needed
# by the wheel build stage.
COPY rust rust
COPY rust-toolchain.toml rust-toolchain.toml
COPY tools/build_rust.py tools/build_rust.py
COPY build_rust.sh build_rust.sh

# Cap cargo parallelism to avoid exhausting the CI host's open-file limit
# (rustc spawns enough concurrent processes to hit RLIMIT_NOFILE otherwise).
ENV CARGO_BUILD_JOBS=4

# BuildKit can run this stage in parallel with csrc-build. Keep Rust on a
# separate local sccache daemon while sharing the same remote cache backend.
ENV SCCACHE_SERVER_PORT=4227

# Build with a stable version so this target snapshot is keyed only by Rust
# inputs. The child stage below relinks the crates that embed the exact version.
RUN --mount=type=cache,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,target=/root/.cargo/git,sharing=locked \
    --mount=type=secret,id=aws-credentials,target=/root/.aws/credentials,required=false \
    if [ "$USE_SCCACHE" = "1" ]; then \
        if [ -n "${SCCACHE_ENDPOINT}" ]; then export SCCACHE_ENDPOINT="${SCCACHE_ENDPOINT}"; fi; \
        export RUSTC_WRAPPER=sccache; \
        sccache --show-stats; \
    fi \
    && SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+docker.cache" bash build_rust.sh \
    && if [ "$USE_SCCACHE" = "1" ]; then \
        sccache --show-stats; \
    fi

# Relink with the exact Git-derived package version.
FROM rust-build-cache AS rust-build

RUN --mount=type=cache,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,target=/root/.cargo/git,sharing=locked \
    --mount=type=bind,source=.git,target=.git \
    SETUPTOOLS_SCM_PRETEND_METADATA="{dirty=false}" bash build_rust.sh
#################### RUST BUILD IMAGE ####################

#################### CSRC BUILD IMAGE ####################
FROM base AS csrc-build

ARG INSTALL_RUBIN_PRERELEASE
ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install build dependencies
COPY requirements/build/cuda.txt requirements/build/cuda.txt
COPY use_existing_torch.py use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=60
ENV UV_INDEX_STRATEGY="unsafe-best-match"
# Use copy mode to avoid hardlink failures with Docker cache mounts
ENV UV_LINK_MODE=copy

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing build requirements with Rubin prerelease PyTorch..." \
        && python3 use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing build requirements without torch..." \
        && python3 use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        && echo "Installing torch nightly..." \
        && uv pip install --python /opt/venv/bin/python3 $(cat torch_lib_versions.txt | grep -i "^torch=" | xargs) --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing build requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi

WORKDIR /workspace

COPY pyproject.toml setup.py CMakeLists.txt ./
COPY tools/build_rust.py tools/build_rust.py
COPY cmake cmake/
COPY csrc csrc/
COPY vllm/envs.py vllm/envs.py
COPY vllm/__init__.py vllm/__init__.py

# max jobs used by Ninja to build extensions
ARG max_jobs
ENV MAX_JOBS=${max_jobs}
# number of threads used by nvcc
ARG nvcc_threads=1
ENV NVCC_THREADS=$nvcc_threads

ARG USE_SCCACHE
ARG SCCACHE_ENDPOINT

# Flag to control whether to use pre-built vLLM wheels
ARG VLLM_USE_PRECOMPILED=""
ARG VLLM_MERGE_BASE_COMMIT=""
ARG VLLM_MAIN_CUDA_VERSION=""

# Use dummy version for csrc-build wheel (only .so files are extracted, version doesn't matter)
ENV SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+csrc.build"

# Use existing torch for nightly and Rubin prerelease builds
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ] || \
        [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 use_existing_torch.py --prefix; \
    fi

# Provision one bare Python per `requires-python` entry; cmake reads
# DEEPGEMM_PYTHON_INTERPRETERS to build DeepGEMM `_C` for each. See
# cmake/external_projects/deepgemm.cmake for the full picture.
COPY tools/setup_deepgemm_pythons.sh tools/build_deepgemm_C.py tools/
ENV DEEPGEMM_VENV_PREFIX=/opt/dgenv
RUN --mount=type=cache,target=/root/.cache/uv \
    tools/setup_deepgemm_pythons.sh > /tmp/dg_pythons.txt

# Build the vLLM wheel
# if USE_SCCACHE is set, use sccache to speed up compilation
# AWS credentials mounted at ~/.aws/credentials for sccache S3 auth (optional)
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=secret,id=aws-credentials,target=/root/.aws/credentials,required=false \
    if [ "$USE_SCCACHE" = "1" ]; then \
        if [ -n "${SCCACHE_ENDPOINT}" ]; then export SCCACHE_ENDPOINT="${SCCACHE_ENDPOINT}"; fi \
        && export CMAKE_BUILD_TYPE=Release \
        && export VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED}" \
        && export VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_MERGE_BASE_COMMIT}" \
        && export VLLM_MAIN_CUDA_VERSION="${VLLM_MAIN_CUDA_VERSION}" \
        && export VLLM_DOCKER_BUILD_CONTEXT=1 \
        && export DEEPGEMM_PYTHON_INTERPRETERS=$(cat /tmp/dg_pythons.txt) \
        && sccache --show-stats \
        && python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp38 \
        && sccache --show-stats; \
    fi

ARG vllm_target_device="cuda"
ENV VLLM_TARGET_DEVICE=${vllm_target_device}
ENV CCACHE_DIR=/root/.cache/ccache
RUN --mount=type=cache,target=/root/.cache/ccache \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "$USE_SCCACHE" != "1" ]; then \
        # Clean any existing CMake artifacts
        rm -rf .deps && \
        mkdir -p .deps && \
        export VLLM_USE_PRECOMPILED="${VLLM_USE_PRECOMPILED}" && \
        export VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_MERGE_BASE_COMMIT}" && \
        export VLLM_DOCKER_BUILD_CONTEXT=1 && \
        export DEEPGEMM_PYTHON_INTERPRETERS=$(cat /tmp/dg_pythons.txt) && \
        python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp38; \
    fi

#################### CSRC BUILD IMAGE ####################

#################### EXTENSIONS BUILD IMAGE ####################
# Build DeepEP - runs in PARALLEL with csrc-build
# This stage is independent and doesn't affect csrc cache
FROM base AS extensions-build
ARG TARGETARCH
ARG CUDA_VERSION
ARG INSTALL_RUBIN_PRERELEASE
ARG TRITON_INSTALL_FROM_SOURCE_REPO
ARG TRITON_INSTALL_FROM_SOURCE_REVISION
ARG max_jobs

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
ENV UV_HTTP_TIMEOUT=60
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_LINK_MODE=copy

WORKDIR /workspace

# Build DeepEP wheels
COPY tools/ep_kernels/install_python_libraries.sh /tmp/install_python_libraries.sh
# Defaults moved here from tools/ep_kernels/install_python_libraries.sh for centralized version management
ARG DEEPEP_COMMIT_HASH=d4f41e4e93
ARG NVSHMEM_VER
ARG NCCL_VERSION
RUN --mount=type=cache,target=/opt/uv/cache \
    mkdir -p /tmp/ep_kernels_workspace/dist && \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        # The Rubin CUDA builder provides NCCL in its architecture-specific \
        # toolkit directory rather than as a Python package. Give DeepEP a \
        # stable prefix that also exists in the Ubuntu runtime image. \
        # nvcr.io/nvidia/cuda-dl-base installs NCCL as Ubuntu packages (/usr/include, multiarch /usr/lib/<triplet>). \
        NCCL_HEADER=$(find /usr/local/cuda/targets /usr/include -name nccl.h -print -quit) \
        && test -n "${NCCL_HEADER}" \
        && NCCL_LIBRARY=$(find -H /usr/local/cuda/targets /usr/lib -name libnccl.so.2 -print -quit) \
        && test -n "${NCCL_LIBRARY}" \
        && { [ "${NCCL_HEADER}" -ef /usr/include/nccl.h ] || ln -sf "${NCCL_HEADER}" /usr/include/nccl.h; } \
        && { [ "${NCCL_LIBRARY}" -ef /usr/lib/libnccl.so.2 ] || ln -sf "${NCCL_LIBRARY}" /usr/lib/libnccl.so.2; } \
        && ln -sf libnccl.so.2 /usr/lib/libnccl.so \
        && export EP_NCCL_ROOT_DIR=/usr; \
    fi && \
    CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1) && \
    if [ -n "$NCCL_VERSION" ]; then \
        echo "nvidia-nccl-cu${CUDA_MAJOR}==${NCCL_VERSION}" \
            > /tmp/nccl-override.txt && \
        export UV_OVERRIDE=/tmp/nccl-override.txt; \
    fi && \
    export TORCH_CUDA_ARCH_LIST='9.0a 10.0a' && \
    /tmp/install_python_libraries.sh \
        --workspace /tmp/ep_kernels_workspace \
        --mode wheel \
        ${DEEPEP_COMMIT_HASH:+--deepep-ref "$DEEPEP_COMMIT_HASH"} \
        ${NVSHMEM_VER:+--nvshmem-ver "$NVSHMEM_VER"} && \
    find /tmp/ep_kernels_workspace/nvshmem -name '*.a' -delete

# Build Triton from source when a repository is configured. Triton 3.8 pins
# ptxas-blackwell 13.3, which cannot assemble SM107. Rubin CUDA 13.4 and 13.5
# builds use their SM107-capable system ptxas during the wheel build and at
# runtime.
COPY tools/build_triton_from_source.sh /tmp/build_triton_from_source.sh
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=cache,id=triton-source-${TARGETARCH},target=/root/.triton,sharing=locked \
    --mount=type=cache,id=triton-source-ccache-${TARGETARCH},target=/root/.cache/ccache,sharing=locked \
    set -eux; \
    TRITON_WORKSPACE=/tmp/triton_from_source_workspace; \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ] \
        && [ -z "${TRITON_INSTALL_FROM_SOURCE_REPO}" ]; then \
        echo "Rubin prerelease builds require TRITON_INSTALL_FROM_SOURCE_REPO" >&2; \
        exit 1; \
    elif [ -z "${TRITON_INSTALL_FROM_SOURCE_REPO}" ] \
        && [ -n "${TRITON_INSTALL_FROM_SOURCE_REVISION}" ]; then \
        echo "TRITON_INSTALL_FROM_SOURCE_REVISION requires TRITON_INSTALL_FROM_SOURCE_REPO" >&2; \
        exit 1; \
    elif [ -n "${TRITON_INSTALL_FROM_SOURCE_REPO}" ]; then \
        qwen_pkgs zlib-devel -- zlib1g-dev; \
        CUDA_MAJOR_MINOR=$(echo "${CUDA_VERSION}" | cut -d. -f1,2); \
        if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
            case "${CUDA_MAJOR_MINOR}" in \
                13.4|13.5) \
                    export TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas \
                    ;; \
                *) \
                    echo "Unsupported Rubin CUDA version: ${CUDA_MAJOR_MINOR}" >&2; \
                    exit 1 \
                    ;; \
            esac; \
        fi; \
        TRITON_WORKSPACE="${TRITON_WORKSPACE}" \
        MAX_JOBS="${max_jobs:-}" \
            bash /tmp/build_triton_from_source.sh; \
    else \
        mkdir -p "${TRITON_WORKSPACE}/dist"; \
        printf '%s\n' disabled > "${TRITON_WORKSPACE}/dist/build-state"; \
        (cd "${TRITON_WORKSPACE}/dist" \
            && sha256sum build-state > wheel.sha256); \
    fi
#################### EXTENSIONS BUILD IMAGE ####################

#################### WHEEL BUILD IMAGE ####################

FROM base AS build
# setuptools-scm records the build day in the local version. A measured lock
# supplies that UTC day without changing the Git-derived source identity.
COPY requirements/qwen-lock/source-date-epoch /tmp/qwen-source-date-epoch
ARG TARGETPLATFORM
ARG INSTALL_RUBIN_PRERELEASE

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install build dependencies
COPY requirements/build/cuda.txt requirements/build/cuda.txt
COPY use_existing_torch.py use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=60
ENV UV_INDEX_STRATEGY="unsafe-best-match"
# Use copy mode to avoid hardlink failures with Docker cache mounts
ENV UV_LINK_MODE=copy

RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing build requirements with Rubin prerelease PyTorch..." \
        && python3 use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt; \
    elif [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing build requirements without torch..." \
        && python3 use_existing_torch.py --prefix \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        && echo "Installing torch nightly..." \
        && uv pip install --python /opt/venv/bin/python3 $(cat torch_lib_versions.txt | grep -i "^torch=" | xargs) --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing build requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/build/cuda.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi

WORKDIR /workspace

# Copy pre-built csrc wheel directly
COPY --from=csrc-build /workspace/dist /precompiled-wheels
COPY . .

# Drop the pre-built Rust artifacts into the source tree. setup.py detects
# them and ships them as-is, skipping the local Rust build.
COPY --from=rust-build /workspace/vllm/vllm-rs vllm/vllm-rs
COPY --from=rust-build /workspace/vllm/_rust_*.so vllm/

ARG GIT_REPO_CHECK=0
RUN --mount=type=bind,source=.git,target=.git \
    if [ "$GIT_REPO_CHECK" != "0" ]; then bash tools/check_repo.sh ; fi

ARG vllm_target_device="cuda"
ENV VLLM_TARGET_DEVICE=${vllm_target_device}

# Skip adding +precompiled suffix to version (preserves git-derived version)
ENV VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=1

# Use existing torch for nightly and Rubin prerelease builds
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ] || \
        [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        python3 use_existing_torch.py --prefix; \
    fi \
    && if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        sed -Ei '/^[[:space:]]*(flashinfer-python|nvidia-cutlass-dsl\[cu13\]|quack-kernels)[[:space:]]*==/Id' \
            requirements/cuda.txt; \
    fi

# Build the vLLM wheel
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=.git,target=.git \
    if [ -s /tmp/qwen-source-date-epoch ]; then \
        SOURCE_DATE_EPOCH=$(cat /tmp/qwen-source-date-epoch); \
        export SOURCE_DATE_EPOCH; \
    fi \
    && if [ "${vllm_target_device}" = "cuda" ]; then \
        export VLLM_USE_PRECOMPILED=1; \
        export VLLM_PRECOMPILED_WHEEL_LOCATION=$(ls /precompiled-wheels/*.whl); \
    fi && \
    python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp38

# Record the wheel checksum so downstream stages can bust their layer cache
# when the wheel changes, without copying the wheel itself into the image.
RUN sha256sum dist/*.whl > dist/wheel.sha256

# Copy extension wheels from extensions-build stage for later use
COPY --from=extensions-build /tmp/ep_kernels_workspace/dist /tmp/ep_kernels_workspace/dist

# Record the EP kernels wheel checksum for the same cache-busting purpose.
RUN sha256sum /tmp/ep_kernels_workspace/dist/*.whl \
    > /tmp/ep_kernels_workspace/dist/wheels.sha256

# Check the size of the CUDA 13 wheel uploaded to PyPI
COPY .buildkite/check-wheel-size.py check-wheel-size.py
# sync the default value with .buildkite/check-wheel-size.py
ARG VLLM_MAX_SIZE_MB=500
ENV VLLM_MAX_SIZE_MB=$VLLM_MAX_SIZE_MB
ARG RUN_WHEEL_CHECK=false
RUN if [ "$RUN_WHEEL_CHECK" = "true" ] && \
        [ "${CUDA_VERSION%%.*}" = "13" ]; then \
        python3 check-wheel-size.py dist; \
    else \
        echo "Skipping wheel size check."; \
    fi

#################### WHEEL BUILD IMAGE ####################

#################### DEV IMAGE ####################
FROM base AS dev

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=60
ENV UV_INDEX_STRATEGY="unsafe-best-match"
# Use copy mode to avoid hardlink failures with Docker cache mounts
ENV UV_LINK_MODE=copy

# Install libnuma-dev, required by fastsafetensors (fixes #20384)
RUN qwen_pkgs numactl-devel -- libnuma-dev


# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install development dependencies
COPY requirements/common.txt requirements/common.txt
COPY requirements/lint.txt requirements/lint.txt
COPY requirements/test/cuda.in requirements/test/cuda.in
COPY requirements/test/cuda.txt requirements/test/cuda.txt
COPY requirements/dev.txt requirements/dev.txt
COPY use_existing_torch.py use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing dev requirements plus torch nightly..." \
        && python3 use_existing_torch.py --prefix \
        && cat torch_lib_versions.txt >> requirements/test/cuda.in \
        && uv pip compile requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && uv pip install --python /opt/venv/bin/python3 $(cat torch_lib_versions.txt | xargs) --pre \
        -r requirements/dev.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing dev requirements..." \
        && uv pip install --python /opt/venv/bin/python3 -r requirements/dev.txt \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi

#################### DEV IMAGE ####################
#################### vLLM installation IMAGE ####################
# image with vLLM installed
FROM ${CUDA_DEV_FILES_IMAGE} AS cuda-dev-files

FROM ${FINAL_BASE_IMAGE} AS vllm-runtime-base
# Enroot maps one UID: APT must use that UID in its download sandbox.
RUN echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99rootless

ARG INSTALL_RUBIN_PRERELEASE
ARG CUDA_VERSION
ARG PYTHON_VERSION
ARG NCCL_VERSION
ARG DEADSNAKES_MIRROR_URL
ARG DEADSNAKES_GPGKEY_URL
ARG GET_PIP_URL

COPY requirements/qwen-lock/ /opt/qwen-image/
# Only the serving stages inherit these constraints. Compilation stages keep
# their independent build dependency resolution.
ENV PIP_CONSTRAINT=/opt/qwen-image/pre-dynamo.txt \
    UV_CONSTRAINT=/opt/qwen-image/pre-dynamo.txt

# Keep the output image's CUDA metadata aligned with the selected toolkit.
# This also normalizes prerelease base images with four-component metadata for
# OCI runtimes that evaluate NVIDIA's CUDA driver requirement.
ENV CUDA_VERSION=${CUDA_VERSION}

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /vllm-workspace


# Python version string for paths (e.g., "312" for 3.12)
RUN PYTHON_VERSION_STR=$(echo ${PYTHON_VERSION} | sed 's/\.//g') && \
    echo "export PYTHON_VERSION_STR=${PYTHON_VERSION_STR}" >> /etc/environment

# Install Python and system dependencies
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        software-properties-common \
        curl \
        sudo \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 \
    && if [ ! -z ${DEADSNAKES_MIRROR_URL} ] ; then \
        if [ ! -z "${DEADSNAKES_GPGKEY_URL}" ] ; then \
            mkdir -p -m 0755 /etc/apt/keyrings ; \
            curl -L ${DEADSNAKES_GPGKEY_URL} | gpg --dearmor > /etc/apt/keyrings/deadsnakes.gpg ; \
            sudo chmod 644 /etc/apt/keyrings/deadsnakes.gpg ; \
            echo "deb [signed-by=/etc/apt/keyrings/deadsnakes.gpg] ${DEADSNAKES_MIRROR_URL} $(lsb_release -cs) main" > /etc/apt/sources.list.d/deadsnakes.list ; \
        fi ; \
    else \
        for i in 1 2 3; do \
            add-apt-repository -y ppa:deadsnakes/ppa && break || \
            { echo "Attempt $i failed, retrying in 5s..."; sleep 5; }; \
        done ; \
    fi \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-venv \
        libibverbs-dev \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 1 \
    && update-alternatives --set python3 /usr/bin/python${PYTHON_VERSION} \
    && ln -sf /usr/bin/python${PYTHON_VERSION}-config /usr/bin/python3-config \
    && rm -f /usr/lib/python${PYTHON_VERSION}/EXTERNALLY-MANAGED \
    && curl -sS ${GET_PIP_URL} | python${PYTHON_VERSION} \
    && python3 --version && python3 -m pip --version

# CUDA development files for runtime JIT compilation (FlashInfer, DeepGEMM, EP kernels and the GDN CUDA extensions
# all compile at runtime). nvcr.io/nvidia/cuda-dl-base:*-runtime already ships nvcc/ptxas/cicc, the cudart and CCCL
# headers and nvrtc.h, but not the cuRAND/cuBLAS headers, and it has no CUDA apt repository. Those headers come from
# the matching devel image (CUDA_DEV_FILES_IMAGE); the runtime image has the libraries themselves (same versions), so
# only the unversioned dev symlinks are added. Paths are the arm64 (sbsa) CUDA 13.4 layout of both images.
COPY --from=cuda-dev-files \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_discrete.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_discrete2.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_globals.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_kernel.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_lognormal.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_mrg32k3a.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_mtgp32.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_mtgp32_host.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_mtgp32_kernel.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_mtgp32dc_p_11213.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_normal.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_normal_static.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_philox4x32_x.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_poisson.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_precalc.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/curand_uniform.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/cublas.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/cublasLt.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/cublasXt.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/cublas_api.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/cublas_v2.h \
    /usr/local/cuda-13.4/targets/sbsa-linux/include/
RUN set -e; \
    [ "$(echo "${CUDA_VERSION}" | cut -d. -f1,2)" = 13.4 ] \
        || { echo "CUDA ${CUDA_VERSION}: update the CUDA 13.4 dev-file paths above" >&2; exit 1; }; \
    lib=/usr/local/cuda-13.4/targets/sbsa-linux/lib; \
    for pair in libcublas.so:libcublas.so.13 libcublasLt.so:libcublasLt.so.13 libcurand.so:libcurand.so.10; do \
        link="${pair%%:*}"; target="${pair#*:}"; \
        test -e "$lib/$target" || { echo "missing $lib/$target in the runtime base" >&2; exit 1; }; \
        [ -e "$lib/$link" ] || ln -s "$target" "$lib/$link"; \
    done; \
    apt-get update -y; \
    # Required by fastsafetensors (fixes #20384); numactl CLI for NUMA binding at runtime. Ubuntu packages only.
    apt-get install -y --no-install-recommends libnuma-dev numactl; \
    rm -rf /var/lib/apt/lists/*; \
    inc=/usr/local/cuda/include; \
    for h in cuda_runtime.h nvrtc.h curand.h cublas_v2.h cublasLt.h; do test -f "$inc/$h"; done; \
    nvcc --version; test -x /usr/local/cuda/bin/ptxas

# Ensures nvcc/ptxas (installed above, needed at runtime for FlashInfer/
# DeepGEMM/EP kernel JIT compilation) are reachable on PATH. Harmless no-op
# if already set by FINAL_BASE_IMAGE.
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
# No CUDA forward-compat libcuda on the default library path: nvcr.io/nvidia/cuda-dl-base puts
# /usr/local/cuda/compat/lib first (its entrypoint, skipped by pyxis/enroot, normally decides). Hosts with a newer
# driver than the compat one (for example a VR-NVL72 host) would fail CUDA init with error 803. The server launch decides per host
# driver (configs/_shared/cuda-compat.sh).
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"

# Apply the CUDA 13.4-only libcurand compatibility link described in the build
# stage. CUDA 13.5 uses its native libcurand.so.11. DeepEP expects NCCL directly
# under its configured /usr prefix, while Ubuntu installs it in a multiarch
# subdirectory - but that symlink is only possible when NCCL is already
# present (e.g. nvcr.io/nvidia/cuda-dl-base bundles it; a bare-CUDA image
# doesn't, and gets it later via the standard nvidia-nccl-cu* pip package,
# UV_OVERRIDE below). Check reality (whether libnccl.so.2 is actually found)
# and tolerate not finding it instead of failing the build.
RUN if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        CUDA_MAJOR_MINOR=$(echo "${CUDA_VERSION}" | cut -d. -f1,2) \
        && if [ "${CUDA_MAJOR_MINOR}" = "13.4" ]; then \
            CURAND_LIBRARY=$(find -H /usr/local/cuda /usr/lib -name libcurand.so.10 \
                -print -quit) \
            && test -n "${CURAND_LIBRARY}" \
            && ln -sf "${CURAND_LIBRARY}" \
                /usr/local/cuda/lib64/libcurand.so.11; \
        elif [ "${CUDA_MAJOR_MINOR}" = "13.5" ]; then \
            CURAND_LIBRARY=$(find -H /usr/local/cuda /usr/lib -name libcurand.so.11 \
                -print -quit) \
            && test -n "${CURAND_LIBRARY}" \
            && ! readlink -f "${CURAND_LIBRARY}" | grep -q 'libcurand\.so\.10'; \
        else \
            echo "Unsupported Rubin CUDA version: ${CUDA_MAJOR_MINOR}" >&2; \
            exit 1; \
        fi \
        && if NCCL_LIBRARY=$(find /usr/lib -name libnccl.so.2 -print -quit) \
            && [ -n "${NCCL_LIBRARY}" ]; then \
            if [ "${NCCL_LIBRARY}" != "/usr/lib/libnccl.so.2" ]; then \
                ln -sf "${NCCL_LIBRARY}" /usr/lib/libnccl.so.2; \
            fi \
            && ln -sf libnccl.so.2 /usr/lib/libnccl.so; \
        fi \
        && ldconfig; \
    fi

# Install uv for faster pip installs
RUN python3 -m pip install uv

# Environment for uv
# Redirect uv's managed Python and download cache out of /root/ so downstream
# images (`FROM vllm/vllm-openai` + `USER <uid>`) and direct non-root runs
# (`docker run --user <uid>:<gid>`) can read and execute them. See #15174,
# #15359, #31959.
ENV UV_HTTP_TIMEOUT=60
ENV UV_INDEX_STRATEGY="unsafe-best-match"
ENV UV_LINK_MODE=copy
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
ENV UV_CACHE_DIR=/opt/uv/cache
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" \
    && chgrp -R 0 /opt/uv \
    && chmod -R g+rwX,a+rX /opt/uv

# DeepEPv2 GIN requires NCCL >= 2.30.4 at both compile and runtime. torch pins
# an older version as a transitive dep; this override forces uv to use our
# pinned version whenever nvidia-nccl-cu* is resolved.
RUN CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1) && \
    if [ -n "$NCCL_VERSION" ]; then \
        echo "nvidia-nccl-cu${CUDA_MAJOR}==${NCCL_VERSION}" \
            > /etc/uv-overrides.txt; \
    else \
        touch /etc/uv-overrides.txt; \
    fi
ENV UV_OVERRIDE=/etc/uv-overrides.txt

# ----------------------------------------------------------------------
# Non-root support (opt-in)
# ----------------------------------------------------------------------
# Create a conventional `vllm` user (UID 2000, GID 0) so the image can be
# run under `--user 2000:0` or the opt-in `vllm-openai-nonroot` target.
#
# Design notes:
#   * GID 0 + group-writable cache dirs follow the OpenShift arbitrary-UID
#     pattern, so any UID that is a member of group 0 at runtime can write
#     to /home/vllm and /opt/uv without additional chown work.
#   * The default `vllm-openai` image keeps `USER root`, so every existing
#     `docker run vllm/vllm-openai ...` / K8s manifest / `FROM vllm/vllm-openai`
#     + `RUN uv pip install --system ...` flow is unchanged.
#   * The entrypoint wrapper below is only used by `vllm-openai-nonroot`; it
#     handles the OpenShift arbitrary-UID case (UID not in /etc/passwd).
# See #31959 and docs/deployment/docker.md.
RUN useradd --uid 2000 --gid 0 --create-home --home-dir /home/vllm \
        --shell /bin/bash vllm \
    && mkdir -p /home/vllm/.cache /home/vllm/.config \
    && chown -R 2000:0 /home/vllm \
    && chmod -R g+rwX /home/vllm \
    # Allow the entrypoint wrapper to append a /etc/passwd entry for an
    # arbitrary runtime UID that shares GID 0. Without this, `whoami`, bash's
    # `\u` prompt, `id -un`, and anything else that calls `getpwuid()`
    # directly return "I have no name!" for OpenShift-style arbitrary UIDs.
    # This matches the convention used by Red Hat UBI base images.
    && chgrp 0 /etc/passwd /etc/group \
    && chmod g=u /etc/passwd /etc/group
COPY docker/entrypoints/vllm-nonroot-entrypoint.sh \
    /usr/local/bin/vllm-nonroot-entrypoint.sh
RUN chmod 0755 /usr/local/bin/vllm-nonroot-entrypoint.sh

# Enable CUDA forward compatibility by setting '-e VLLM_ENABLE_CUDA_COMPATIBILITY=1'
# Only needed for datacenter/professional GPUs with older drivers.
# See: https://docs.nvidia.com/deploy/cuda-compatibility/
ENV VLLM_ENABLE_CUDA_COMPATIBILITY=0

# ============================================================
# SLOW-CHANGING DEPENDENCIES BELOW
# These are the expensive layers that we want to cache
# ============================================================

# Install PyTorch and core CUDA dependencies
# This is ~2GB and rarely changes
ARG PYTORCH_CUDA_INDEX_BASE_URL
COPY requirements/common.txt /tmp/common.txt
COPY requirements/cuda.txt /tmp/requirements-cuda.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements,target=/tmp/vllm-requirements,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ] && \
        [ ! -f /tmp/vllm-requirements/rubin-prerelease.txt ]; then \
        echo "INSTALL_RUBIN_PRERELEASE=true requires requirements/rubin-prerelease.txt" >&2; \
        exit 1; \
    fi && \
    if [ "$(echo $CUDA_VERSION | cut -d. -f1)" = "12" ]; then \
        sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/' /tmp/requirements-cuda.txt; \
        sed -i 's/^humming-kernels\[cu13\]/humming-kernels[cu12]/' /tmp/requirements-cuda.txt; \
    fi && \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        uv pip install --system \
            -c /tmp/vllm-requirements/rubin-torch-arm64-py312.lock \
            -r /tmp/vllm-requirements/rubin-prerelease.txt \
        && sed -Ei '/^[[:space:]]*(torch|torchvision|torchaudio)[[:space:]]*==/Id' /tmp/requirements-cuda.txt \
        && if [ -s "$UV_CONSTRAINT" ]; then \
            sed -Ei '/^[[:space:]]*nvidia-cutlass-dsl\[cu13\][[:space:]]*==/Id' /tmp/requirements-cuda.txt; \
        fi \
        && uv pip install --system -r /tmp/requirements-cuda.txt \
        && uv pip install --system \
            -c /tmp/vllm-requirements/rubin-torch-arm64-py312.lock \
            -r /tmp/vllm-requirements/rubin-prerelease.txt \
        && printf '%s\n' \
            "/usr/local/lib/python${PYTHON_VERSION}/dist-packages/nvpl/lib" \
            > /etc/ld.so.conf.d/vllm-rubin-python.conf \
        && ldconfig; \
    else \
        uv pip install --system \
            -r /tmp/requirements-cuda.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi && \
    rm /tmp/requirements-cuda.txt /tmp/common.txt

# Install FlashInfer JIT cache (requires CUDA-version-specific index URL)
# https://docs.flashinfer.ai/installation.html
# From versions.json: .flashinfer.version
ARG FLASHINFER_VERSION=0.6.18.post1
RUN --mount=type=cache,target=/opt/uv/cache \
    if [ "${INSTALL_RUBIN_PRERELEASE}" != "true" ]; then \
        uv pip install --system flashinfer-jit-cache==${FLASHINFER_VERSION} \
            --index-url https://flashinfer.ai/whl/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi

# ============================================================
# OPENAI API SERVER DEPENDENCIES
# Pre-install these to avoid reinstalling on every vLLM wheel rebuild
# ============================================================

# Install gdrcopy (saves ~6s per build)
# TODO (huydhn): There is no prebuilt gdrcopy package on 12.9 at the moment
ARG GDRCOPY_CUDA_VERSION=12.8
ARG GDRCOPY_OS_VERSION=Ubuntu24_04
ARG TARGETPLATFORM
COPY tools/install_gdrcopy.sh /tmp/install_gdrcopy.sh
# Some Rubin FINAL_BASE_IMAGE choices (internal Rubin CUDA images,
# nvcr.io/nvidia/cuda-dl-base) already provide GDRCopy; others don't, so it
# falls through to the normal install below. Check reality (ldconfig) rather
# than inferring from which FINAL_BASE_IMAGE flag is set.
RUN set -eux; \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ] && ldconfig -p | grep -q 'libgdrapi\.so'; then \
        true; \
    else \
        case "${TARGETPLATFORM}" in \
          linux/arm64) UUARCH="aarch64" ;; \
          linux/amd64) UUARCH="x64" ;; \
          *) echo "Unsupported TARGETPLATFORM: ${TARGETPLATFORM}" >&2; exit 1 ;; \
        esac; \
        /tmp/install_gdrcopy.sh \
            "${GDRCOPY_OS_VERSION}" "${GDRCOPY_CUDA_VERSION}" "${UUARCH}"; \
    fi; \
    rm /tmp/install_gdrcopy.sh

# Install vllm-openai dependencies (saves ~2.6s per build)
# These are stable packages that don't depend on vLLM itself
# From versions.json: .openai_server_extras.timm, .openai_server_extras.runai_model_streamer
ARG TIMM_VERSION=">=1.0.17"
ARG RUNAI_MODEL_STREAMER_VERSION=">=0.15.7"
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system accelerate 'modelscope<1.38' \
        "timm${TIMM_VERSION}" "runai-model-streamer[s3,gcs,azure]${RUNAI_MODEL_STREAMER_VERSION}"

# ============================================================
# VLLM INSTALLATION (depends on build stage)
# ============================================================

FROM vllm-runtime-base AS vllm-base

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install vLLM wheel first, so that torch etc will be installed.
# Check whether to install torch nightly instead of release for this build.
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
# Copy only the wheel checksum (a few bytes) so a wheel change invalidates this
# install layer. The wheel itself is bind-mounted below and never enters the
# image. Without this the bind mount is not part of the layer cache key, so a
# warm BuildKit agent can skip the install and ship a stale wheel.
COPY --from=build /workspace/dist/wheel.sha256 /tmp/vllm-wheel.sha256
RUN --mount=type=bind,from=build,src=/workspace/dist,target=/vllm-workspace/dist \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing torch nightly..." \
        && uv pip install --system $(cat torch_lib_versions.txt | xargs) --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && echo "Installing vLLM..." \
        && uv pip install --system dist/*.whl --verbose \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing vLLM..." \
        && uv pip install --system dist/*.whl --verbose \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi

RUN --mount=type=cache,target=/opt/uv/cache \
. /etc/environment && \
uv pip list

# Pytorch now installs NVSHMEM, setting LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Install EP kernels wheels (DeepEP) that have been built in the `build` stage.
# As with the vLLM wheel above, copy only the checksum to bust the layer cache
# and bind-mount the wheel for the actual install to keep it out of the image.
COPY --from=build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=build,src=/tmp/ep_kernels_workspace/dist,target=/vllm-workspace/ep_kernels/dist \
    --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system ep_kernels/dist/*.whl --verbose \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.')

# CUDA image changed from /usr/local/nvidia to /usr/local/cuda in 12.8 but will
# return to /usr/local/nvidia in 13.0 to allow container providers to mount drivers
# consistently from the host (see https://github.com/vllm-project/vllm/issues/18859).
# Until then, add /usr/local/nvidia/lib64 before the image cuda path to allow override.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}

# Copy examples and benchmarks at the end to minimize cache invalidation
COPY examples examples
COPY benchmarks benchmarks
COPY ./vllm/collect_env.py .
#################### vLLM installation IMAGE ####################
#################### TEST IMAGE ####################
# Stable dependencies for the unit testing image
FROM vllm-runtime-base AS test-deps

ARG PYTHON_VERSION
ARG TARGETPLATFORM

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=60
ENV UV_INDEX_STRATEGY="unsafe-best-match"
# Use copy mode to avoid hardlink failures with Docker cache mounts
ENV UV_LINK_MODE=copy

RUN apt-get update -y \
    && apt-get install -y git

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install development dependencies (for testing)
COPY requirements/common.txt requirements/common.txt
COPY requirements/lint.txt requirements/lint.txt
COPY requirements/test/cuda.in requirements/test/cuda.in
COPY requirements/test/cuda.txt requirements/test/cuda.txt
COPY requirements/dev.txt requirements/dev.txt
COPY use_existing_torch.py use_existing_torch.py
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
RUN --mount=type=cache,target=/opt/uv/cache \
    CUDA_MAJOR="${CUDA_VERSION%%.*}"; \
    if [ "$CUDA_MAJOR" -ge 12 ]; then \
        if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
            echo "Installing dev requirements plus torch nightly..." \
            && python3 use_existing_torch.py --prefix \
            && cat torch_lib_versions.txt >> requirements/test/cuda.in \
            && uv pip compile requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
            && uv pip install --system $(cat torch_lib_versions.txt | xargs) --pre \
            -r requirements/dev.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
        else \
            echo "Installing dev requirements..." \
            && if [ "$TARGETPLATFORM" = "linux/arm64" ]; then \
                echo "Recompiling test requirements for arm64..." \
                && uv pip compile requirements/test/cuda.in -o requirements/test/cuda.txt --index-strategy unsafe-best-match \
                --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
            fi \
            && uv pip install --system -r requirements/dev.txt \
            --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
        fi \
    fi

# image to run unit testing suite
# note that this uses vllm installed by `pip`
FROM test-deps AS test

ARG PYTHON_VERSION

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL
ARG PYTORCH_CUDA_INDEX_BASE_URL
ARG PIP_KEYRING_PROVIDER UV_KEYRING_PROVIDER

# We can specify the standard or nightly build of PyTorch
ARG PYTORCH_NIGHTLY

# Install vLLM and EP kernel wheels after the stable test dependencies so
# source-only changes do not invalidate the dependency layers above.
COPY --from=base /workspace/torch_lib_versions.txt torch_lib_versions.txt
COPY --from=build /workspace/dist/wheel.sha256 /tmp/vllm-wheel.sha256
RUN --mount=type=bind,from=build,src=/workspace/dist,target=/vllm-workspace/dist \
    --mount=type=cache,target=/opt/uv/cache \
    if [ "${PYTORCH_NIGHTLY}" = "1" ]; then \
        echo "Installing torch nightly..." \
        && uv pip install --system $(cat torch_lib_versions.txt | xargs) --pre \
        --index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.') \
        && echo "Installing vLLM..." \
        && uv pip install --system dist/*.whl --verbose \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/nightly/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    else \
        echo "Installing vLLM..." \
        && uv pip install --system dist/*.whl --verbose \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.'); \
    fi

# Pytorch now installs NVSHMEM, setting LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

COPY --from=build /tmp/ep_kernels_workspace/dist/wheels.sha256 /tmp/ep-kernels-wheels.sha256
RUN --mount=type=bind,from=build,src=/tmp/ep_kernels_workspace/dist,target=/vllm-workspace/ep_kernels/dist \
    --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system ep_kernels/dist/*.whl --verbose \
        --extra-index-url ${PYTORCH_CUDA_INDEX_BASE_URL}/cu$(echo $CUDA_VERSION | cut -d. -f1,2 | tr -d '.')

# See the matching comment in the vllm-base stage.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}

ADD . /vllm-workspace/

# install development dependencies (for testing)
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --system -e tests/vllm_test_utils

# enable fast downloads from hf (for testing)
ENV HF_XET_HIGH_PERFORMANCE 1

# increase timeout for hf downloads (for testing)
ENV HF_HUB_DOWNLOAD_TIMEOUT 60

# Catch GPU<->CPU syncs in execute_model/sample_tokens
ENV VLLM_GPU_SYNC_CHECK=error

# Copy in the v1 package for testing (it isn't distributed yet)
COPY vllm/v1 /usr/local/lib/python${PYTHON_VERSION}/dist-packages/vllm/v1

# Source code is used in the `python_only_compile.sh` test
# We hide it inside `src/` so that this source code
# will not be imported by other tests
RUN mkdir src
RUN mv vllm src/vllm
#################### TEST IMAGE ####################

#################### OPENAI API SERVER ####################
# base openai image with additional requirements, for any subsequent openai-style images
FROM vllm-base AS vllm-openai-base
ARG TARGETPLATFORM
ARG INSTALL_KV_CONNECTORS=false
ARG INSTALL_RUBIN_PRERELEASE
ARG TRITON_INSTALL_FROM_SOURCE_REPO
ARG CUDA_VERSION
# Required, no default: the vLLM commit of the build context (dependencies.json: VR_NVL72_VLLM_COMMIT for
# VR-NVL72, VLLM_COMMIT for GB300). The build passes the selected system's pin.
ARG VLLM_BUILD_COMMIT
ARG VLLM_BUILD_PIPELINE
ARG VLLM_BUILD_URL
ARG VLLM_IMAGE_TAG

ARG PIP_INDEX_URL UV_INDEX_URL
ARG PIP_EXTRA_INDEX_URL UV_EXTRA_INDEX_URL

# This timeout (in seconds) is necessary when installing some dependencies via uv since it's likely to time out
# Reference: https://github.com/astral-sh/uv/pull/1694
ENV UV_HTTP_TIMEOUT=60

# install kv_connectors if requested
# Do not add +PTX here; see the main TORCH_CUDA_ARCH_LIST comment above.
ARG torch_cuda_arch_list='10.0 10.3 10.7f'
ENV TORCH_CUDA_ARCH_LIST=${torch_cuda_arch_list}
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements/kv_connectors.txt,target=/tmp/kv_connectors.txt,ro \
    CUDA_MAJOR="${CUDA_VERSION%%.*}"; \
    CUDA_VERSION_DASH=$(echo $CUDA_VERSION | cut -d. -f1,2 | tr '.' '-'); \
    CUDA_HOME=/usr/local/cuda; \
    # lmcache requires explicit specifying CUDA_HOME
    BUILD_PKGS="libcusparse-dev-${CUDA_VERSION_DASH} \
                libcublas-dev-${CUDA_VERSION_DASH} \
                libcusolver-dev-${CUDA_VERSION_DASH}"; \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ] && [ ! -f /etc/apt/sources.list.d/cuda.list ] \
        && ! ls /etc/apt/sources.list.d/ 2>/dev/null | grep -qi cuda; then \
        echo "INSTALL_KV_CONNECTORS=true needs a CUDA apt repository for its source-build fallback; the NGC base has none" >&2; \
        exit 1; \
    fi; \
    if [ "$INSTALL_KV_CONNECTORS" = "true" ]; then \
        uv pip install --system -r /tmp/kv_connectors.txt --no-build || ( \
            # if the above fails, install from source
            apt-get update -y && \
            apt-get install -y --no-install-recommends --allow-change-held-packages ${BUILD_PKGS} && \
            uv pip install --system -r /tmp/kv_connectors.txt --no-build-isolation && \
            apt-get purge -y ${BUILD_PKGS} && \
            # clean up -dev packages, keep runtime libraries
            rm -rf /var/lib/apt/lists/* \
        ); \
        # The default mooncake wheel links libcudart.so.12, so on CUDA 13 swap in the
        # cuda13 variant. Uninstall first; both ship the `mooncake` package.
        # Mirrors .buildkite/scripts/install-kv-connectors.sh.
        MOONCAKE_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('mooncake-transfer-engine'))" 2>/dev/null || true) && \
        if [ "${CUDA_MAJOR}" = "13" ] && [ -n "${MOONCAKE_VERSION}" ]; then \
            uv pip uninstall --system mooncake-transfer-engine 2>/dev/null || true; \
            uv pip install --system "mooncake-transfer-engine-cuda13==${MOONCAKE_VERSION}"; \
        fi; \
    fi

# Mooncake registers GPU memory for RDMA via nvidia-peermem by default. Hosts
# without that module loaded (e.g. GB200) must pass WITH_NVIDIA_PEERMEM=0 at run
# time; see docs/features/mooncake_connector_usage.md. Deliberately not an ENV
# here so the image does not override mooncake's own default.

# Install Rubin prerelease dependencies when explicitly requested. Keep this
# after the public vLLM and KV connector dependency pins installed above.
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,source=requirements,target=/tmp/vllm-requirements,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
        echo "Installing Rubin prerelease requirements..." \
        && uv pip install --system \
            -c /tmp/vllm-requirements/rubin-torch-arm64-py312.lock \
            -r /tmp/vllm-requirements/rubin-prerelease.txt; \
    fi

# FlashInfer 0.6.18.post1 + the upstream sm_107 dense block-scaled GEMM sources, as the branch's
# tools/install_flashinfer_sm107.py does; after the prerelease reinstall above so nothing restores the stock files.
RUN --mount=type=bind,source=tools/install_flashinfer_sm107.py,target=/tmp/install_flashinfer_sm107.py,ro \
    if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then python3 /tmp/install_flashinfer_sm107.py; fi

# Swap the pre-Dynamo Triton for its source build. The final lock names the
# source wheel's exact temporary version; the installer uses --no-deps.
COPY --from=extensions-build \
    /tmp/triton_from_source_workspace/dist/wheel.sha256 \
    /tmp/triton-source-wheel.sha256
COPY tools/install_triton_from_source.sh /tmp/install_triton_from_source.sh
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=bind,from=extensions-build,source=/tmp/triton_from_source_workspace/dist,target=/tmp/triton-source-dist,ro \
    if [ -n "${TRITON_INSTALL_FROM_SOURCE_REPO}" ]; then \
        CUDA_MAJOR_MINOR=$(echo "${CUDA_VERSION}" | cut -d. -f1,2); \
        if [ "${INSTALL_RUBIN_PRERELEASE}" = "true" ]; then \
            case "${CUDA_MAJOR_MINOR}" in \
                13.4|13.5) \
                    UV_CONSTRAINT=/opt/qwen-image/runtime.txt \
                    TRITON_SYSTEM_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
                    TRITON_EXPECTED_PTXAS_VERSION="${CUDA_MAJOR_MINOR}" \
                        bash /tmp/install_triton_from_source.sh \
                            /tmp/triton-source-dist \
                            /tmp/triton-source-wheel.sha256 \
                    ;; \
                *) \
                    echo "Unsupported Rubin CUDA version: ${CUDA_MAJOR_MINOR}" >&2; \
                    exit 1 \
                    ;; \
            esac; \
        else \
            UV_CONSTRAINT=/opt/qwen-image/runtime.txt \
                bash /tmp/install_triton_from_source.sh \
                /tmp/triton-source-dist \
                /tmp/triton-source-wheel.sha256; \
        fi; \
    fi \
    && rm -f \
        /tmp/install_triton_from_source.sh \
        /tmp/triton-source-wheel.sha256

ENV VLLM_USAGE_SOURCE production-docker-image
ENV VLLM_BUILD_COMMIT=${VLLM_BUILD_COMMIT:-unknown} \
    VLLM_BUILD_PIPELINE=${VLLM_BUILD_PIPELINE:-local} \
    VLLM_BUILD_URL=${VLLM_BUILD_URL:-} \
    VLLM_IMAGE_TAG=${VLLM_IMAGE_TAG:-local/vllm-openai:dev}
LABEL org.opencontainers.image.source="https://github.com/vllm-project/vllm" \
      org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
      org.opencontainers.image.version="${VLLM_IMAGE_TAG}" \
      org.opencontainers.image.url="${VLLM_BUILD_URL}" \
      ai.vllm.build.commit="${VLLM_BUILD_COMMIT}" \
      ai.vllm.build.pipeline="${VLLM_BUILD_PIPELINE}" \
      ai.vllm.build.url="${VLLM_BUILD_URL}" \
      ai.vllm.image.tag="${VLLM_IMAGE_TAG}"

# define sagemaker first, so it is not default from `docker build`
FROM vllm-openai-base AS vllm-sagemaker

COPY examples/deployment/sagemaker-entrypoint.sh .
RUN chmod +x sagemaker-entrypoint.sh
ENTRYPOINT ["./sagemaker-entrypoint.sh"]

FROM vllm-openai-base AS vllm-openai

# To run the image as non-root, either build the `vllm-openai-nonroot` target
# below, or in a derived Dockerfile uncomment the following line and ensure
# any additional layers chgrp-0 / chmod-g+rwX paths they write to. The `vllm`
# user (UID 2000, GID 0) is already created in the `vllm-base` stage.
# See docs/deployment/docker.md.
# USER vllm
ENTRYPOINT ["vllm", "serve"]
#################### OPENAI API SERVER ####################

#################### OPENAI API SERVER (NON-ROOT, OPT-IN) ####################
# Non-root-ready variant of `vllm-openai`. Built via:
#   docker build --target vllm-openai-nonroot -t vllm:openai-nonroot \
#       -f docker/Dockerfile .
#
# Runtime behavior:
#   * Default USER is `vllm` (UID 2000, GID 0) created in `vllm-base`.
#   * HOME is /home/vllm, pre-created group-0-writable so arbitrary UIDs in
#     group 0 (OpenShift / `--user <uid>:0`) can also use the image.
#   * Entrypoint wrapper handles the "UID not in /etc/passwd" case for truly
#     arbitrary UIDs by falling back HOME/USER to sane writable defaults.
#   * All cache/config envs (HF_HOME, VLLM_CACHE_ROOT, TRITON_CACHE_DIR, ...)
#     remain unset so their library defaults resolve to $HOME/.cache/... ,
#     which is writable.
FROM vllm-openai AS vllm-openai-nonroot

USER vllm
WORKDIR /home/vllm
ENTRYPOINT ["/usr/local/bin/vllm-nonroot-entrypoint.sh"]
#################### OPENAI API SERVER (NON-ROOT, OPT-IN) ####################

# Extend the root vllm-openai stage, preserving its entrypoint and engine stack.
FROM ${VLLM_IMAGE} AS qwen-unified
ARG DYNAMO_VERSION
# An external VLLM_IMAGE does not inherit vllm-runtime-base, so stage the
# current context's constraints and verifier here as well.
COPY requirements/qwen-lock/ /opt/qwen-image/
ENV PIP_CONSTRAINT=/opt/qwen-image/runtime.txt \
    UV_CONSTRAINT=/opt/qwen-image/runtime.txt

# The engine must be a pinned build of the merged branch (no vllm overlays).
RUN case "${VLLM_BUILD_COMMIT:-}" in ''|unknown|PENDING*) \
      echo "VLLM_BUILD_COMMIT is not a pinned vLLM commit: '${VLLM_BUILD_COMMIT:-}'" >&2; exit 1;; esac

# Do not use ai-dynamo[vllm]: it can replace the pinned engine with upstream vLLM.
RUN python3 - "$DYNAMO_VERSION" <<'PY_DYNAMO'
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile

version = sys.argv[1]
if not version:
    raise ValueError("DYNAMO_VERSION must come from Qwen configs/dependencies.json")
protected = {name: importlib.metadata.version(name) for name in ("vllm", "torch", "transformers")}
with tempfile.TemporaryDirectory() as directory:
    constraints = Path(directory) / "constraints.txt"
    constraints.write_text("".join(f"{name}=={value}\n" for name, value in protected.items()))
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check",
        "-c", str(constraints), "ai-dynamo==" + version,
    ], check=True)
for name, expected in {**protected, "ai-dynamo": version}.items():
    actual = importlib.metadata.version(name)
    if actual != expected:
        raise RuntimeError(f"Dynamo image build changed {name}: expected {expected}, got {actual}")
print(json.dumps({**protected, "ai-dynamo": version}, sort_keys=True))
receipt = Path("/opt/qwen-image")
receipt.mkdir(parents=True, exist_ok=True)
(receipt / "packages.json").write_text(json.dumps({
    "protected": protected, "ai-dynamo": version,
    "packages": {p.metadata["Name"]: p.version for p in importlib.metadata.distributions()},
}, indent=2, sort_keys=True) + "\n")
PY_DYNAMO

RUN python3 -m dynamo.frontend --help > /dev/null

RUN if [ -f /opt/qwen-image/inventory.json ]; then \
        python3 /opt/qwen-image/verify.py /opt/qwen-image/inventory.json; \
    fi

LABEL ai.qwen.dynamo.version="${DYNAMO_VERSION}"
