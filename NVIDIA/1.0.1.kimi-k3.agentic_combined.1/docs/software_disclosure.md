# Software disclosure: Kimi K3 on VR-NVL72_VR-288GB_aarch64x32_TRTLLM-Dynamo

## Serving stack

| Component | Version | Source |
| --- | --- | --- |
| TensorRT-LLM | `1.3.0rc25.post1` | The public branch [`feat/k3_26.08`](https://github.com/NVIDIA/TensorRT-LLM/tree/feat/k3_26.08) at commit [`e8a5275c`](https://github.com/NVIDIA/TensorRT-LLM/commit/e8a5275c4f8a4070110096368339ce03ba3a2011), built for CUDA architecture 107 with the package pins [container/README.md](../src/kimi-k3/container/README.md) lists; `K3_SYSTEM=rubin` [container/build.sh](../src/kimi-k3/container/build.sh) builds the commit |
| Dynamo | `1.6.0.dev20260918` | `ai-dynamo` and `ai-dynamo-runtime` wheels from PyPI; the frontend is rebuilt from [ai-dynamo/dynamo `a9792dbe`](https://github.com/ai-dynamo/dynamo/tree/a9792dbe2402d379232f0aa88eb647cddb78dcab) with [dynamo/kimi-k3.patch](../src/kimi-k3/dynamo/kimi-k3.patch) |
| Model | `nvidia/Kimi-K3-NVFP4` at `b2428a0b` | [Hugging Face](https://huggingface.co/nvidia/Kimi-K3-NVFP4/tree/b2428a0b83a8b712ff2e1a8448a103d4175341f1) |
| Drafter | `Inferact/Kimi-K3-DSpark` at `cf6b8244` | [Hugging Face](https://huggingface.co/Inferact/Kimi-K3-DSpark/tree/cf6b8244620e7ea4b0651d214f28e89eac75bed6); DSpark speculative decoding on the decode workers |

## Images

| Role | What ran | What `src/` and `system_desc.json` name |
| --- | --- | --- |
| Serving | NVIDIA's `kimi-k3-dynamo` Rubin build, imported to SquashFS; the same file at every point, recorded without a digest | `kimi-k3-dynamo@sha256:2cd9c50158c5111884089499581d44093d0ec5193a9c2c13345c422732b90000` (tag `20261024`): an Enroot import of this digest holds the same files, byte for byte, as the SquashFS file that ran. `K3_SYSTEM=rubin` [container/build.sh](../src/kimi-k3/container/build.sh) builds the image from public sources |
| Client | `ghcr.io/mlcommons/endpoints@sha256:1523051b141437b25083924d6428082f435713516eee71c54ae207b393900b2d` (`d3c57f2`) | the same |
| SWE-bench agent and evaluation, at C15, C24, C32 and C192 | NVIDIA's ARM64 builds of the SWE-bench Verified images | no registry; [build_and_push.py](https://github.com/mlcommons/endpoints/blob/d3c57f2eba127c819e5a8fd83101d9e5f4e15fce/examples/10_Agentic_Inference/build_and_push.py) at `d3c57f2` builds the images (tag `v4.1.0-arm64`) and pushes them to the registry passed as `SWE_IMAGE_REGISTRY` |

## Client and server (rules §2.1.1)

Each point is one Slurm job on 8 four-GPU nodes (32 GPUs), the nodes its `point.yaml` lists in `nodes_used`.
The benchmark client and the Dynamo frontend run on the node of the first decode worker, so HTTP traffic
stays on that host: at C15, C24, C32 and C192 the client reaches the frontend at `http://127.0.0.1:8000`,
and at C64, C96, C112, C512, C1024 and C1536 at the node's own address on port 8000, which the kernel also
delivers over loopback. Prefill and decode workers exchange the KV cache through UCX, which chooses the
transport: the recipes clear `UCX_NET_DEVICES` and `UCX_TLS`. At C15, C24, C32 and C192 the same client run
then scores SWE-bench Verified with the Endpoints SWE-bench service at `d3c57f2`, on the client node.
Baseline network latency: 0.76 ms over loopback for either path (median HTTP time to first byte, measured on a Vera Rubin node of the same cluster).

