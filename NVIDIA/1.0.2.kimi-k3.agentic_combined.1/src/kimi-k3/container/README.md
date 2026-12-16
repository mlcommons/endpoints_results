# Kimi K3 server container

## Build from source

On an ARM64 host with Docker, Git, Git LFS and Make, run from this repository's root:

```bash
bash NVIDIA/src/kimi-k3/container/gb300/build.sh   # GB300 -> kimi-k3-dynamo:gb300-local
```

Each script clones TensorRT-LLM at the commit of the published image, builds it on the NGC PyTorch base, then adds
Dynamo, the Kimi K3 patches, both frontend variants and the FlashInfer metadata.

| | GB300 |
| --- | --- |
| TensorRT-LLM | `feat/k3_26.08` at `fcf87668` |
| CUDA architectures | `100-real;103-real;107-real` |
| Pinned packages | `flashinfer-python` 0.6.18.post1, `cuda-python` 13.4.4, `cuda-core` 1.2.2 |

## Prebuilt container

NVIDIA's prebuilt image is `kimi-k3-dynamo@sha256:167be6637053ef1201e666d2a9d1bff1bab6b64086f487e359c43b9392772ed5` (tag
`kimi-k3-dynamo:20261118`): a Linux ARM64 image with Dynamo, patches and metadata already installed.

