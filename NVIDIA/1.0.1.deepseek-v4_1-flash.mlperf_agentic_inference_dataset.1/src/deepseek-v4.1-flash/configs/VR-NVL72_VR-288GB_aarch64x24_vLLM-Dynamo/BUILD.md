# Build the DeepSeek-V4.1-Flash VR NVL72 x24 containers

Build on a native ARM64 host with Docker and Buildx. Publish the resulting
images to a registry accessible to the Slurm compute nodes. These instructions
use public sources for the serving image and SWE-bench evaluation images.
The benchmark client uses the published MLCommons Endpoints image.
See [Benchmark client](#benchmark-client).

## Serving image inputs

| Component | Source / version |
| --- | --- |
| vLLM | [zihaok/vllm](https://github.com/zihaok/vllm/commit/d63b8107b7081598c098bb34f1acc995f7ff36f5), `d63b8107b7081598c098bb34f1acc995f7ff36f5` |
| CUDA | `13.4.1` |
| PyTorch and CUDA Python | The pinned source's `requirements/rubin-prerelease.txt` |
| NCCL | `2.32.3` |
| NIXL | Built against the image's PyTorch with `BUILD_NIXL=true` |
| Dynamo | `ai-dynamo==1.6.0.dev20261016` |
| etcd | `3.5.21`, Linux ARM64 |
| vLLM plugin | [zihaok/vllm_plugin](https://github.com/zihaok/vllm_plugin/tree/f51c0953e85b3e562d23df7053f79fcc6569d425), `f51c0953e85b3e562d23df7053f79fcc6569d425` |

A rebuild produces its own image digest. Record that digest and use it in
`VLLM_CONTAINER_IMAGE` in [slurm_env.yaml](slurm_env.yaml).

## Build the vLLM base

```bash
git clone https://github.com/zihaok/vllm.git vllm-x24
cd vllm-x24
git checkout --detach d63b8107b7081598c098bb34f1acc995f7ff36f5
git fetch --no-tags https://github.com/vllm-project/vllm.git 'refs/tags/v*:refs/tags/v*'
git rev-parse HEAD

docker buildx inspect endpoints-buildx >/dev/null 2>&1 || \
  docker buildx create --name endpoints-buildx --driver docker-container
docker buildx inspect endpoints-buildx --bootstrap
docker buildx build --builder endpoints-buildx --load --platform linux/arm64 \
  --build-arg max_jobs=32 \
  --build-arg nvcc_threads=8 \
  --build-arg GIT_REPO_CHECK=1 \
  --build-arg CUDA_VERSION=13.4.1 \
  --build-arg torch_cuda_arch_list="10.0" \
  --build-arg INSTALL_KV_CONNECTORS=true \
  --build-arg INSTALL_RUBIN_PRERELEASE=true \
  --build-arg TRITON_INSTALL_FROM_SOURCE_REPO=https://github.com/triton-lang/triton.git \
  --build-arg TRITON_INSTALL_FROM_SOURCE_REVISION=3f6e41132b5edf639bfb872ad73d4688765e08b8 \
  --build-arg BUILD_NIXL=true \
  --build-arg NCCL_VERSION=2.32.3 \
  --build-arg RUN_WHEEL_CHECK=false \
  --build-arg BUILD_BASE_IMAGE=pytorch/manylinuxaarch64-builder:cuda13.4@sha256:487d5f86222afdfda9426da96332ca2603ff0c5024c56bd1b363241240ef7a8e \
  --build-arg FINAL_BASE_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.08-cuda13.4-devel-ubuntu24.04@sha256:843a5e81ed49ad2a2787aa10e48e926dc1f9440522a122ec2a637c27039fc77d \
  --target vllm-openai --progress plain \
  -t vllm-x24:base -f docker/Dockerfile .
```

## Add Dynamo, etcd and the plugin

Keep the base image's installed serving packages constrained while adding
Dynamo. Install the plugin with `--no-deps`, as its public instructions require.
The recipe enables it through `VLLM_PLUGINS=sm107_megamoe`.

```bash
export DYNAMO_BUILD_DIR=$(mktemp -d)
docker run --rm --entrypoint python3 vllm-x24:base \
  -c 'from importlib.metadata import version; print("\n".join(f"{name}=={version(name)}" for name in ("vllm", "torch", "transformers", "flashinfer-python", "nvidia-cutlass-dsl")))' \
  > "$DYNAMO_BUILD_DIR/serving-constraints.txt"
cat "$DYNAMO_BUILD_DIR/serving-constraints.txt"

git clone https://github.com/zihaok/vllm_plugin.git "$DYNAMO_BUILD_DIR/plugin"
git -C "$DYNAMO_BUILD_DIR/plugin" checkout --detach f51c0953e85b3e562d23df7053f79fcc6569d425

cat > "$DYNAMO_BUILD_DIR/Dockerfile" <<'EOF'
FROM vllm-x24:base
COPY serving-constraints.txt /opt/serving-constraints.txt
RUN uv pip install --system --constraint /opt/serving-constraints.txt \
      'ai-dynamo==1.6.0.dev20261016'
COPY plugin /opt/vllm-plugin
RUN uv pip install --system --no-deps /opt/vllm-plugin
RUN curl -fL https://github.com/etcd-io/etcd/releases/download/v3.5.21/etcd-v3.5.21-linux-arm64.tar.gz \
      -o /tmp/etcd.tar.gz \
    && tar -xzf /tmp/etcd.tar.gz -C /tmp \
    && install -m 0755 /tmp/etcd-v3.5.21-linux-arm64/etcd /usr/local/bin/etcd \
    && install -m 0755 /tmp/etcd-v3.5.21-linux-arm64/etcdctl /usr/local/bin/etcdctl \
    && rm -rf /tmp/etcd.tar.gz /tmp/etcd-v3.5.21-linux-arm64
RUN python3 -c 'from importlib.metadata import version; from pathlib import Path; expected = dict(line.split("==", 1) for line in Path("/opt/serving-constraints.txt").read_text().splitlines()); actual = {name: version(name) for name in expected}; assert actual == expected, (expected, actual); assert version("ai-dynamo") == "1.6.0.dev20261016"'
EOF

docker build --platform linux/arm64 -t vllm-x24:serving "$DYNAMO_BUILD_DIR"
docker run --rm --entrypoint etcd vllm-x24:serving --version
```

On an ARM64 VR GPU host, validate the Python entry points before publishing:

```bash
docker run --rm --gpus all --entrypoint python3 vllm-x24:serving \
  -c 'import importlib; [importlib.import_module(name) for name in ("vllm", "dynamo.frontend", "dynamo.vllm", "vllm_sm107_megamoe")]'
```

Publish under your own registry and inspect the resulting digest:

```bash
export PUBLISHED_IMAGE=registry.example.com/your-project/vllm-dynamo:dsv41-x24
docker login registry.example.com
docker tag vllm-x24:serving "$PUBLISHED_IMAGE"
docker push "$PUBLISHED_IMAGE"
docker buildx imagetools inspect "$PUBLISHED_IMAGE"
```

Set `VLLM_CONTAINER_IMAGE` in `slurm_env.yaml` to
`docker://registry.example.com/your-project/vllm-dynamo@sha256:<published-digest>`.

## Build the ARM64 SWE-bench images

The [MLCommons builder](https://github.com/mlcommons/endpoints/blob/520eb4d/examples/10_Agentic_Inference/build_and_push.py)
at Endpoints revision `520eb4d` builds the first 200 verified instances and
publishes the instance images with tag `v4.1.0-arm64`.
Run this on a native ARM64 Docker host:

```bash
git clone https://github.com/mlcommons/endpoints.git endpoints-swe-images
cd endpoints-swe-images
git checkout --detach 520eb4d
python3 -m venv .venv-swe-images
.venv-swe-images/bin/pip install 'swebench==4.1.0'
docker login registry.example.com
export SWE_IMAGE_REGISTRY=registry.example.com/your-project/swebench-arm64
REGISTRY="$SWE_IMAGE_REGISTRY" WORKERS=16 \
  .venv-swe-images/bin/python examples/10_Agentic_Inference/build_and_push.py
```

Set `SWE_IMAGE_REGISTRY` in `slurm_env.yaml` to the same registry/repository
prefix. Supply only the prefix; the service appends each instance name and
image tag. Follow the [README](README.md) to provision the host service,
download datasets and launch points.

## Benchmark client

Pull the published client image:

```bash
docker pull ghcr.io/mlcommons/endpoints:520eb4d
```

The shared `ENDPOINT_CONTAINER_IMAGE` is
`docker://ghcr.io/mlcommons/endpoints:520eb4d`; Pyxis pulls it when a task starts.
