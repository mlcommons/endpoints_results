# Software disclosure: Qwen3.6-35B-A3B on VR-NVL72_VR-288GB_aarch64x4_vLLM-Dynamo

## Serving stack

| Component | Version | Source |
| --- | --- | --- |
| vLLM | `0.1.dev1+g1af1c6493.d20261106.cu134` | [CentML/vllm `mlperf-end-multiturn-v1.0-qwen-union`](https://github.com/CentML/vllm/tree/mlperf-end-multiturn-v1.0-qwen-union) at commit `1af1c649355f747b7bd8aa6ed36446675f0ebc86`, which the recipes pin ([BUILD.md](../src/qwen3.6-35b-a3b/BUILD.md)) and `system_desc.json` names |
| Dynamo | `ai-dynamo==1.6.0.dev20261021`, built from ai-dynamo/dynamo `bc2b62478adc7c64055e0e99507adecb8b58bff3` | PyPI |
| PyTorch | `2.15.0.dev20260908+cu134` | PyTorch nightly index, installed by the build ([BUILD.md](../src/qwen3.6-35b-a3b/BUILD.md)) |
| Transformers | `5.22.1` | PyPI |
| FlashInfer | `0.6.18.post1` (cu134 jit-cache) | PyPI, installed by the build ([BUILD.md](../src/qwen3.6-35b-a3b/BUILD.md)) |
| CUDA | 13.4.1 | `nvcr.io/nvidia/cuda-dl-base:26.09-cuda13.4` build and runtime bases ([BUILD.md](../src/qwen3.6-35b-a3b/BUILD.md)) |
| Model | `Qwen/Qwen3.6-35B-A3B` at `995ad96e`, BF16 weights quantized online to MXFP8 | [Hugging Face](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/995ad96eacd98c81ed38be0c5b274b04031597b0) |
| Speculative decoding | the checkpoint's native MTP head with five draft tokens at C32–C1024, and an MXFP8 draft lm_head for draft steps of at most 128 rows (256 at C1024) ([calibration notes](calibration.adoc)) | the same checkpoint |

## Images

| Role | What ran | What `src/` and `system_desc.json` name |
| --- | --- | --- |
| Client | `ghcr.io/mlcommons/endpoints:d3c57f2` (`sha256:1523051b141437b25083924d6428082f435713516eee71c54ae207b393900b2d`) | the same |
| SWE-bench agent and evaluation, at C32, C36, C64 and C192 | NVIDIA's native ARM64 `sweb.eval.arm64.<instance_id>:v4.1.0-arm64` images | `SWE_IMAGE_REGISTRY` names the site's registry; [build_and_push.py](https://github.com/mlcommons/endpoints/blob/d3c57f2eba127c819e5a8fd83101d9e5f4e15fce/examples/10_Agentic_Inference/build_and_push.py) at `d3c57f2` builds the images (tag `v4.1.0-arm64`) and pushes them there |

The SWE-bench Verified images are published for x86 only. NVIDIA does not publish its ARM64 builds, because of the
Anaconda terms of service.

## Client and server (rules §2.1.1)

Each point serves the model with four native TP1 vLLM engines, each behind a Dynamo vLLM sidecar, and one Dynamo
frontend on one four-GPU Vera Rubin node. At every point the benchmark client (and, at C32, C36, C64 and C192, the
SWE-bench service and its task containers) ran on the second node of the server's Slurm job, whose GPUs are idle,
and reached the frontend over HTTP at the server node's address on the 400 Gb/s Ethernet port of the BlueField-4
integrated network controller: one routed hop
([`configs/_shared/coallocate-client.yaml`](../src/qwen3.6-35b-a3b/configs/_shared/coallocate-client.yaml)). Each
point's `config.yaml` records its client's settings: `num_workers: 64` and `enable_cpu_affinity: true` at every point.

The benchmark client is the Endpoints `d3c57f2` reference client. §2.1.1 allows the client to share the data center
or a local network with the server, and the client-to-server latency is inside every timing.

Baseline network latency of that path, measured between two nodes of the same system, not during these runs (100
ICMP echoes at 0.2 s intervals; 200 HTTP GETs with `curl` against `python3 -m http.server` on the server node's
Ethernet address):

| Path | ICMP round trip min / avg / max (ms) | TCP connect p50 / p90 (ms) | HTTP first byte p50 / p90 (ms) |
| --- | --- | --- | --- |
| Client node → server node | 0.172 / 0.393 / 0.509 | 0.389 / 0.406 | 1.245 / 1.352 |

HTTP first byte includes the time `python3 -m http.server` takes to answer; the TCP connect time is the network part.
