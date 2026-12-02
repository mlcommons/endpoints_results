# Software disclosure (§8.4)

Every point used this stack. Per-point server flags are in each point's `server_configs/`; build and reproduction
steps are in `src/gentic/README.md`.

| Component | Version |
|---|---|
| Serving framework | vLLM v0.32.0 (commit `5df63a7203cdb9328d824a27b682e77c7b9928be`), unmodified, Rust frontend. Image `wongcannan/vllm-v0.32.0-nsys-withsrc:v1.0@sha256:aa029202b157c4d320ed4d3e0a2bd098c8861482ead1cab7d506a64e63a0c3ea` (image ID `sha256:55a8799ab06c74489b7341b84cfb1171e1aa86c6f066f03cf74eec725b0fc262`), built `FROM vllm/vllm-openai:v0.32.0` (registry digest `sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34`) by `src/gentic/src/benchmarking/docker/vllm_server.dockerfile` (`VLLM_BASE_TAG=v0.32.0`, `VLLM_COMMIT=5df63a7203cdb9328d824a27b682e77c7b9928be`), which adds the Nsight Systems CLI (unused) and the vLLM source at that commit |
| Accelerator libraries (in the vLLM image) | CUDA 13.0 (cudart 13.0.96), PyTorch 2.13.0+cu130, NCCL 2.30.7, cuDNN 9.20.0.48, cuBLAS 13.1.1.3, FlashInfer 0.7.0.post1, Triton 3.7.1; FlashMLA and DeepGEMM bundled with vLLM |
| GPU driver | NVIDIA 595.58.03 (CUDA 13.2); 8x NVIDIA H200, VBIOS 96.00.A5.00.03, 700 W power limit (default), 1980 MHz max SM clock |
| Firmware | BIOS CUXD670_5.32_v2.05; GPU VBIOS 96.00.A5.00.03 |
| Operating system | Red Hat Enterprise Linux 9.4, kernel 5.14.0-427.13.1.el9_4.x86_64 |
| Container runtime | Docker 27.4.1, NVIDIA Container Toolkit 1.17.3 |
| Benchmark client | MLPerf Endpoints reference client, mlcommons/endpoints `d3c57f2eba127c819e5a8fd83101d9e5f4e15fce`, unmodified. Image `wongcannan/mlperf-endpoints:v1.1@sha256:514e6360b981f2f59300a796f84585edaa4c6401dad352b062d4038dd9b32ea4` (image ID `sha256:a036d11620a656febddd995130a70688503dbcffadfa5d255096ad912ed8629a`), built by `src/gentic/src/benchmarking/docker/inference_endpoint.dockerfile` |
| Router | nginx 1.27.5 (`nginx:1.27-alpine`, image ID `sha256:6769dc3a703c719c1d2756bda113659be28ae16cf0da58dd5fd823d6b9a050ea`): pins each conversation to a data-parallel rank, and resends a request once when its upstream connection fails before a response (`docs/network_topology.md`). Every server also ran with `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300`, which the harness sets for runs behind the router (not in `server_config_resolved.yaml`) |

The points ran on identical nodes of this kind (`provenance.txt` names each point's host). The driver, VBIOS,
power limit, clocks, BIOS, kernel and container runtime above were read on those nodes on 2026-11-06.
