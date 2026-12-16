# Kimi K3 server container

## Build from source

On an ARM64 host with Docker, Git, Git LFS and Make, run from this repository's root:

```bash
bash NVIDIA/src/kimi-k3/container/rubin/build.sh   # Rubin -> kimi-k3-dynamo:rubin-local
```

Each script clones TensorRT-LLM at the commit of the published image, builds it on the NGC PyTorch base, then adds
Dynamo, the Kimi K3 patches, both frontend variants and the FlashInfer metadata.

| | Rubin |
| --- | --- |
| TensorRT-LLM | `feat/k3_26.08` at `ddece08c` |
| CUDA architectures | `107-real` |
| Pinned packages | cuBLAS 13.8.0.4, `flashinfer-python` 0.6.18.post1, `cuda-python` 13.4.4, `cuda-core` 1.2.2 |

## Prebuilt container

NVIDIA's prebuilt image is `kimi-k3-dynamo@sha256:8f93c3ebf8a5a1e609bb5be66f5af40bcd04d78a8647ca5486bf0e3279bedf23` (tag
`kimi-k3-dynamo:20261107`): a Linux ARM64 image with Dynamo, patches and metadata already installed.

