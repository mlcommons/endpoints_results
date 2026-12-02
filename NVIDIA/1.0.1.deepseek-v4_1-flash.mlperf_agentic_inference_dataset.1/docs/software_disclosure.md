# Software disclosure: DeepSeek-V4.1-Flash on VR-NVL72_VR-288GB_aarch64x24_vLLM-Dynamo

## Serving stack

| Component | Version / source |
| --- | --- |
| vLLM | [zihaok/vllm](https://github.com/zihaok/vllm/tree/d63b8107b7081598c098bb34f1acc995f7ff36f5), commit `d63b8107b7081598c098bb34f1acc995f7ff36f5` |
| ai-dynamo | `1.6.0.dev20261016`, PyPI |
| SM107 MegaMoE plugin | [zihaok/vllm_plugin](https://github.com/zihaok/vllm_plugin/tree/f51c0953e85b3e562d23df7053f79fcc6569d425), commit `f51c0953e85b3e562d23df7053f79fcc6569d425` |

## Images

| Role | Image / reproduction |
| --- | --- |
| Serving | `centml-rubin-vllm:dsv41-rubin-disagg-1103@sha256:1c96d83cc2d1a53184a5bf304ee009f5e21385672662a0be79e29546f27a026e`; reproduce with [BUILD.md](../src/deepseek-v4.1-flash/configs/VR-NVL72_VR-288GB_aarch64x24_vLLM-Dynamo/BUILD.md) and set `VLLM_CONTAINER_IMAGE` to your published image |
| Benchmark client | Published image `ghcr.io/mlcommons/endpoints:520eb4d`, selected by `ENDPOINT_CONTAINER_IMAGE` in the reproduction recipe |
| SWE-bench validation | ARM64 instance images, tag `v4.1.0-arm64`; use the linked BUILD.md to build and push them, then set `SWE_IMAGE_REGISTRY` |

The published SWE-bench instance images are x86 only. The ARM64 images must be
built for the reproduction site; redistribution is constrained by the Anaconda
terms of service. The model-level setup script provisions the host SWE-bench service.

## Client and server

Node numbers below are zero-based within the allocation. The Dynamo frontend
runs on node 0. Every allocation stays in one NVLink domain.

| Points | Prefill | Decode / aggregated serving | Client node |
| --- | --- | --- | --- |
| C16, C32, C128, C512, C1024, C2560, C3072 | 2 x DEP2 | 1 x DEP16 | 1 |
| C1408, C6144 | 4 x DEP2 | 1 x DEP16 | 2 |
| C18432 | - (aggregated) | 6 x DEP4 | 5 |

The client uses the host network to reach the frontend. Baseline network latency
(reference): **1.245 ms median HTTP time to first byte**, with **0.389 ms median
TCP connect time**, measured between two nodes of the same system, not during
these runs.

## System settings

The workflows bind each GPU worker to dedicated CPU cores and NUMA memory.
The frontend and client use the remaining CPU masks configured by the recipes.
All GPUs have HBM clocks locked to **4752 MHz** with `nvidia-smi -lmc 4752,4752`;
the workflow verifies the clocks before launch and leaves the lock in place at
job exit.

## Model weights and precision

Original mixed-precision checkpoint: MXFP4 MoE expert weights, FP8 block-scaled
weights and BF16 unquantized tensors. There is no submitter weight quantization
or calibration. Runtime uses FP8 MLA KV cache, MXFP4 indexer keys and dynamic
MXFP8 activation quantization. The checkpoint's native DSpark drafter uses five
draft tokens, block verification and disabled adaptive verification.
See [calibration.adoc](calibration.adoc) for the existing precision and calibration notes.
