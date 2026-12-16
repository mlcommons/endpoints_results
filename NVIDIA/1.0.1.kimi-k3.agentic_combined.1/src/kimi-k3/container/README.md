# Kimi K3 server container

## Build from source

On an ARM64 host with Docker, Git, Git LFS and Make, run from this repository's root:

```bash
K3_SYSTEM=rubin bash NVIDIA/src/kimi-k3/container/build.sh   # Rubin -> kimi-k3-dynamo:rubin-local
```

The script clones TensorRT-LLM at the commit of the published image, builds it on the NGC PyTorch base, then adds
Dynamo, the Kimi K3 patches, both frontend variants and the FlashInfer metadata. 

| | Rubin |
| --- | --- |
| TensorRT-LLM | `feat/k3_26.08` at `e8a5275c` |
| CUDA architectures | `107-real` |
| Pinned packages | cuBLAS 13.8.0.4, `flashinfer-python` 0.6.18.post1, `cuda-python` 13.4.4, `cuda-core` 1.2.2 |

`build.sh --help` lists the overrides, such as `TRTLLM_COMMIT` or `TRTLLM_SRC` to build a local checkout.

## Prebuilt container

NVIDIA's prebuilt image is `kimi-k3-dynamo@sha256:2cd9c50158c5111884089499581d44093d0ec5193a9c2c13345c422732b90000` (tag
`kimi-k3-dynamo:20261024`): a Linux ARM64 image with Dynamo, patches and metadata already installed.

