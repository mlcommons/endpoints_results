# Qwen server image

Each system pins its own vLLM source in [`configs/dependencies.json`](configs/dependencies.json). The Dockerfile
has no default commit: every build must pass `--build-arg VLLM_BUILD_COMMIT=<40-hex commit>` and use a vLLM
checkout at that commit as the build context; a compile without it fails at its first step. The commit is stamped into
the image, and every point's `server.sh` refuses an image built from a commit other than its system's pin.
No vLLM overlay is applied at build time or at run time.

| system | branch / commit pin | image pin |
| --- | --- | --- |
| VR-NVL72 | `mlperf-end-multiturn-v1.0-qwen-union` (`VR_NVL72_VLLM_BRANCH`) at `VR_NVL72_VLLM_COMMIT` (`1af1c649355f747b7bd8aa6ed36446675f0ebc86`) | `VR_NVL72_SERVER_IMAGE` |

The image stamps and builds the commit passed as `VLLM_BUILD_COMMIT`. The points refuse an image whose stamped commit
is not their system's pin in `dependencies.json`.

| | |
| --- | --- |
| `BUILD_BASE_IMAGE` | `nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4-devel-ubuntu24.04@sha256:5a78f43c0ced5796f7cfa1e52277d035f96610d0513c42e9c1eaac6a2a3f4af2`. The build stages install packages with apt on Ubuntu bases (dnf on manylinux bases) and take CPython 3.12 from uv. |
| `FINAL_BASE_IMAGE` | `nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4-runtime-ubuntu24.04@sha256:9452535d44ed0c9abebcf81a1dd8f761e66dd0d6a2d275d153e65fed6a735b37` |
| `CUDA_VERSION` | `13.4.1` |
| `torch_cuda_arch_list` | `10.0 10.3 10.7f`. vLLM's CMake keeps 10.0 and 10.7f for CUDA 13.4; its 10.0 / 10.0f kernels run on sm_103. Runtime `torch.utils.cpp_extension` JIT also uses 10.3. |
| `INSTALL_RUBIN_PRERELEASE` | `true`. This installs the CUDA 13.4 torch nightly, FlashInfer 0.6.18.post1 with the cu134 jit-cache, and runs `tools/install_flashinfer_sm107.py` (the sm_107 GEMM sources). The Triton source pin is in the Dockerfile. |
| FlashInfer K=64 tactics / autotune pin | vLLM features of the branch: `VLLM_FLASHINFER_MXFP8_K64` (default on, sm_107 only) and `VLLM_FLASHINFER_AUTOTUNE_FILE` (set per point). |

The [ARM64 Torch constraints](configs/rubin-torch-arm64-py312.lock) name the three original CPython 3.12-compatible
wheel URLs and their SHA-256 hashes. The nightly index no longer lists these versions.
For the VR-NVL72 source pin, `prepare-package-lock.py` also stages the measured
[Python distribution inventory](configs/vr-nvl72-python-inventory.json), including Transformers 5.22.1.
Where Ubuntu and pip both supply a package, the first version listed is the one Python resolves.
The vLLM stage uses its original pre-Dynamo versions; the final stage checks for missing, additional,
or changed distributions, including shadowed copies. GB300 uses its own vLLM revision and does not
use the VR inventory. This is a serving-environment version lock, not an OS or wheel-byte lock.

```bash
# Docker on native ARM64: full vLLM + Dynamo build of the VR-NVL72 image: VR_NVL72_VLLM_COMMIT on
# VR_NVL72_VLLM_BRANCH (table above).
SYSTEM=VR-NVL72
QWEN_CONFIGS="$(git rev-parse --show-toplevel)/NVIDIA/src/qwen3.6-35b-a3b/configs"
pin() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["variables"][sys.argv[2]]["value"])' "$QWEN_CONFIGS/dependencies.json" "$1"; }
OUTPUT_REGISTRY_IMAGE=<registry>/<namespace>/qwen-server:$SYSTEM
DYNAMO_VERSION=$(pin DYNAMO_VERSION)
VLLM_BRANCH=$(pin VR_NVL72_VLLM_BRANCH)
VLLM_BUILD_COMMIT=$(pin VR_NVL72_VLLM_COMMIT)
docker login <registry>
git clone --branch "$VLLM_BRANCH" https://github.com/CentML/vllm.git vllm
git -C vllm checkout "$VLLM_BUILD_COMMIT"
python3 "$QWEN_CONFIGS/prepare-package-lock.py" vllm
docker buildx build --platform linux/arm64 \
  --file "$QWEN_CONFIGS/Dockerfile" --target qwen-unified \
  --build-arg "BUILD_BASE_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4-devel-ubuntu24.04@sha256:5a78f43c0ced5796f7cfa1e52277d035f96610d0513c42e9c1eaac6a2a3f4af2" \
  --build-arg "FINAL_BASE_IMAGE=nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4-runtime-ubuntu24.04@sha256:9452535d44ed0c9abebcf81a1dd8f761e66dd0d6a2d275d153e65fed6a735b37" \
  --build-arg "CUDA_VERSION=13.4.1" \
  --build-arg "VLLM_BUILD_COMMIT=$VLLM_BUILD_COMMIT" \
  --build-arg "DYNAMO_VERSION=$DYNAMO_VERSION" \
  --tag "$OUTPUT_REGISTRY_IMAGE" --push vllm
```

Set the pushed digest as `VR_NVL72_SERVER_IMAGE` in `configs/dependencies.json`, which ships it as the
placeholder `<vr-nvl72-server-image>`.
