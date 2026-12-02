# Software disclosure (§8.4)

Every point used this stack. Per-point server flags are in each point's `server_configs/`; build and reproduction
steps are in `src/gentic/README.md`.

| Component | Version |
|---|---|
| Serving framework | vLLM v0.32.0 (commit `5df63a7203cdb9328d824a27b682e77c7b9928be`) with a custom patch, Rust frontend. Image `wongcannan/vllm-v0.32.0-patched-nsys-withsrc:v1.0@sha256:e554ced380fe37cc4fa9be6f6ffa7a0a8f79f675f0e21f1ecb8e1b095a8e9adf` (image ID `sha256:c5b45fc7727824acf46af622ae0c01875b06dae8b0e8893b41c9a79b0e24ecd8`), built `FROM` the stock image `wongcannan/vllm-v0.32.0-nsys-withsrc:v1.0@sha256:aa029202b157c4d320ed4d3e0a2bd098c8861482ead1cab7d506a64e63a0c3ea` (image ID `sha256:55a8799ab06c74489b7341b84cfb1171e1aa86c6f066f03cf74eec725b0fc262`), itself built `FROM vllm/vllm-openai:v0.32.0` (registry digest `sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34`) by `src/gentic/src/benchmarking/docker/vllm_server.dockerfile` (`VLLM_BASE_TAG=v0.32.0`, `VLLM_COMMIT=5df63a7203cdb9328d824a27b682e77c7b9928be`), which adds the Nsight Systems CLI (unused) and the vLLM source at that commit, by `src/gentic/src/benchmarking/docker/vllm_server_patched.dockerfile`, which applies our custom patch on top of stock vLLM v0.32.0 (`src/gentic/src/benchmarking/docker/patches/v0.32.0/`, see below) |
| Accelerator libraries (in the vLLM image) | CUDA 13.0 (cudart 13.0.96), PyTorch 2.13.0+cu130, NCCL 2.30.7, cuDNN 9.20.0.48, cuBLAS 13.1.1.3, FlashInfer 0.7.0.post1, Triton 3.7.1; FlashMLA and DeepGEMM bundled with vLLM |
| GPU driver | NVIDIA 595.58.03 (CUDA 13.2); 8x NVIDIA H200, VBIOS 96.00.A5.00.03, 700 W power limit (default), 1980 MHz max SM clock |
| Firmware | BIOS CUXD670_5.32_v2.05; GPU VBIOS 96.00.A5.00.03 |
| Operating system | Red Hat Enterprise Linux 9.4, kernel 5.14.0-427.13.1.el9_4.x86_64 |
| Container runtime | Docker 27.4.1, NVIDIA Container Toolkit 1.17.3 |
| Benchmark client | MLPerf Endpoints reference client, mlcommons/endpoints `d3c57f2eba127c819e5a8fd83101d9e5f4e15fce`, unmodified. Image `wongcannan/mlperf-endpoints:v1.1@sha256:514e6360b981f2f59300a796f84585edaa4c6401dad352b062d4038dd9b32ea4` (image ID `sha256:a036d11620a656febddd995130a70688503dbcffadfa5d255096ad912ed8629a`), built by `src/gentic/src/benchmarking/docker/inference_endpoint.dockerfile` |
| Router | nginx 1.27.5 (`nginx:1.27-alpine`, image ID `sha256:6769dc3a703c719c1d2756bda113659be28ae16cf0da58dd5fd823d6b9a050ea`): pins each conversation to a data-parallel rank, and resends a request once when its upstream connection fails before a response (`docs/network_topology.md`). Every server also ran with `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300`, which the harness sets for runs behind the router (not in `server_config_resolved.yaml`) |

The points ran on identical nodes of this kind (`provenance.txt` names each point's host). The driver, VBIOS,
power limit, clocks, BIOS, kernel and container runtime above were read on those nodes on 2026-11-06.

## Modifications to vLLM v0.32.0

The optimised image is the stock v0.32.0 image with a custom patch applied to vLLM's Python files
(`src/gentic/src/benchmarking/docker/patches/v0.32.0/`; nothing is recompiled):

- Triton kernels for the DeepSeek sparse-attention indexer (`vllm/model_executor/kernels/attention/dsa/candidate_blocks.py`)
  that confine the candidate mask, the candidate selection and the candidate flags to each row's real context instead
  of the whole `max_model_len` width. Off unless `GPL_TOPK_VARIANT`, `GPL_FLAGS_VARIANT` and `GPL_MASK_VARIANT`
  select them, as every point's `vllm_config.env` does. Checked against vLLM's own functions on v0.32.0
  (`GPL_TOPK_CHECK=1`, a short run): 1,680 comparisons, no difference.
- A scheduler change (`vllm/config/speculative.py`, `vllm/config/vllm.py`): DSpark's draft pass is no longer charged
  to the scheduler's token budget, and the number of active sequences is capped so that pass fits in
  `max-num-batched-tokens`.

Run-time settings (environment, in each point's `server_config_resolved.yaml`; none changes a weight's value):

- `VLLM_HUMMING_MOE_GEMM_TYPE=indexed`, `VLLM_HUMMING_INPUT_QUANT_CONFIG={"dtype":"float8e4m3"}`: the MoE expert
  GEMMs (Humming backend, MXFP4 weights) quantize their input activations to FP8 E4M3 (W4A8).
- `VLLM_DISABLED_KERNELS=HummingMxfp8LinearKernel,MarlinMxfp8LinearKernel`: the MXFP8 linear layers run through
  vLLM's `EmulationMxfp8LinearKernel`: their weights are dequantized exactly to BF16 once, at load, and run as
  plain BF16 GEMMs (the server log names the kernel).
- `GPL_MASK_VARIANT`, `GPL_TOPK_VARIANT`, `GPL_FLAGS_VARIANT`: patch 0001's kernels, as above.
