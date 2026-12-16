# Software disclosure: GPT-OSS-120B on GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo

## Software (rules §8.4)

| Component | Version |
| --- | --- |
| Serving framework | Dynamo 1.4.2 |
| Inference engine | TensorRT-LLM 1.3.0rc29, public branch [`feat/gpt-oss_gb300_26.08`](https://github.com/NVIDIA/TensorRT-LLM/tree/feat/gpt-oss_gb300_26.08), commit [`f19ee5a1`](https://github.com/NVIDIA/TensorRT-LLM/commit/f19ee5a1aa889c996b67478d0d0a4885060324cc) |
| Accelerator libraries | FlashInfer 0.6.18 + 2 commits ([`76a20ecb`](https://github.com/maiterth/flashinfer/commit/76a20ecb0c2b70f93522efbd31d549853254304a)), CUDA 13.4.1, PyTorch 2.14.0a0+4fdf77b, NCCL 2.30.7 |
| Driver | 580.173.10 |
| Operating system | Ubuntu 24.04.5 LTS, kernel 6.17.0-1032-nvidia-64k; engine container Ubuntu 24.04.4 LTS |

The engine image is built from these public commits as the line README describes
([Building the engine image](../src/gpt-oss-120b/configs/GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo/README.md#building-the-engine-image)); the full runtime stack is in its
[runtime stack](../src/gpt-oss-120b/configs/GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo/README.md#runtime-stack).

## Client and server (rules §2.1.1)

Each point is one Slurm job on both nodes of the system (`nodes_used`: 2 in every `point.yaml`). The benchmark client
and the LiveCodeBench scorer run on node 0. The Dynamo frontends run on both nodes, and the client sends its requests
over HTTP to every frontend, at the address of the frontend's node:

- to a frontend on node 0, at node 0's own address: over loopback, with no network hops;
- to a frontend on node 1, at node 1's address: over the nodes' 200 Gb/s Ethernet port of the BlueField-3, in one
  network segment, with no IP hop.

Each point's frontend count and client workers are in its configuration files (`point_<C>/`). The client shares
node 0 with that node's GPU workers and the LiveCodeBench scorer; it pins its worker processes to CPU cores
(`enable_cpu_affinity: true`), and the GPU workers keep TensorRT-LLM's own thread placement.

## Baseline network latency

Baseline network latency of both client-to-frontend paths, measured on two nodes of the same cluster and node type, not
during these runs: the client container on node 0 and one Dynamo frontend on each node, placed and launched as the
recipes do, with the frontends idle (no model loaded); 200 sequential HTTP GETs of `/health` per path with `curl`, each
on a new connection, time to first byte (`time_starttransfer`):

| Path | HTTP first byte p50 / p90 (ms) |
| --- | --- |
| Client on node 0 → frontend on node 0, at node 0's address | 0.37 / 0.39 |
| Client on node 0 → frontend on node 1 | 0.42 / 0.50 |
