# Software disclosure: gpt-oss-120b on 8x AMD Instinct MI300X

| Component | Version |
|---|---|
| Recipe and optimization provenance | MangoBoost provided the serving recipe and optimization code used for this submission; Azure adapted the recipe for ND MI300X-v5. |
| Serving framework | vLLM 0.31.0 (image vllm/vllm-openai-rocm@sha256:749f6f3f944f12af49966ac523c1f8573e4b229594b541954bd5f879b4496b1f), stock (no patches) |
| Accelerator software | ROCm 7.2.3 (in the vLLM image) |
| GPU driver | amdgpu 6.8.5 |
| Operating system | Ubuntu 22.04.5 LTS (kernel 5.15.0-1073-azure) |
| Benchmark client | mlcommons/endpoints at commit d3c57f2, unmodified |
| vLLM serve arguments (every server) | `--model /models/<checkpoint> --served-model-name openai/gpt-oss-120b --tensor-parallel-size <TP of the point> --data-parallel-size 1 --quantization quark --dtype bfloat16 --kv-cache-dtype fp8 --max-model-len 36864 --gpu-memory-utilization 0.95 --max-num-batched-tokens 65536 --max-num-seqs 1792 --enable-chunked-prefill --block-size 64 --no-enable-prefix-caching --async-scheduling --disable-log-stats --port <8000 + server index>` |
| Server environment variables | `VLLM_USE_V1=1`, `VLLM_LOGGING_LEVEL=INFO`, `VLLM_ROCM_USE_AITER=1`, `VLLM_ROCM_USE_AITER_MOE=0`, `VLLM_USE_TRITON_FLASH_ATTN=0`, `VLLM_ENGINE_ITERATION_TIMEOUT_S=36000`, `HIP_FORCE_DEV_KERNARG=1`, `USE_FASTSAFETENSOR=1`, `SAFETENSORS_FAST_GPU=1`, `VLLM_TUNED_CONFIG_FOLDER=/moe_configs`, `HIP_VISIBLE_DEVICES=<the server's GPUs>` |
| Parallelism | per point: 8 servers with tensor parallel 1, or 1 server with tensor parallel 8 (each point's `system_desc.json` and `server_configs/servers_from_logs.json`); no expert parallelism |
| Triton MoE config | Kernel tile sizes only. Tensor parallel 1 points: the tuned `src/vllm/moe_configs/E=128,N=2880,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8.json`, from vLLM's `benchmark_moe.py` on random tensors (`scripts/tune_moe_triton.sh`). Tensor parallel 8 points: no tuned file exists for their per-GPU shape (N=360) and vLLM ships none for MI300X, so vLLM used its built-in default tile sizes (its log says "Using default MoE config"). Each point's `system_desc.json` and `server_configs/` state which one its servers loaded. |
| KV cache | FP8 e4m3, scale 1.0 (the checkpoint has no KV-cache scales; attention q and softmax-probability scales are also 1.0); prefix caching off |
| Speculative decoding | none |
| Model | openai/gpt-oss-120b, post-training quantized to FP8 (docs/calibration.adoc) |


For historical points, server arguments and MoE selection are supported by the copied start-up logs.
Environment and CPU/GPU binding are script-derived, not original Docker recordings.
Image IDs and digests inspected during disclosure generation do not establish the historical image.
Hardware detection describes the current node; when amending older results, retain the original
run-time driver and operating-system disclosures rather than substituting a later node upgrade.


## CPU power source

CPU power uses the MLCommons Endpoints Rules Appendix D.2 default: 350 W per
x86 CPU with at most 64 cores, two CPUs provisioned. The source is
`{"value_w": 350, "source_type": "mlc_default", "source": "D.2"}`,
not an Intel-verified TDP specification for the 8480C. The result is labeled
**MLC Estimated Power**. Accelerator TDP retains the AMD MI300X specification.
Reference: https://github.com/mlcommons/endpoints_policies/blob/main/endpoints_rules.md#d2-processors

## Client-to-server topology and supplemental baseline

The benchmark client and vLLM servers used same-host localhost TCP endpoints
(ports 8000-8007 for TP1, port 8000 for TP8), Linux loopback, zero physical
network hops and no external network interconnect on the client/server path.
No contemporaneous baseline latency measurement was captured.

A **supplemental**, post-benchmark TCP echo measurement was made at
2026-10-30T21:02:54.319555+00:00 on kernel 6.8.0-1070-azure: 64-byte echo payload,
100 warmup exchanges and 1,000 measured RTTs over a persistent connection
with TCP_NODELAY. Mean RTT: **0.034468 ms**; median:
**0.033749 ms**; p90: **0.038971 ms**;
p99: **0.050002 ms**.

The test uses a standalone Python echo server, not the original vLLM HTTP
endpoints. It includes Python processing and scheduling, was performed after
the kernel/driver upgrade, and is not evidence of benchmark-time latency.
Raw results: `docs/loopback_baseline.json`. Reproducer:
`src/vllm/scripts/measure_loopback_baseline.py --output /path/to/new-result.json`.
Reviewer acceptance of this supplemental evidence is still required.

## Metadata locations and optional legacy fields

The current rules place model precision, model links/transformation, model
notes and dataset identity/type/link in each point's `point.yaml` (section
8.3). Token-length averages are in `performance/result_summary.json`; required
accuracy results are in `accuracy/accuracy_results.json`. The optional legacy
mirrors of these fields in the system-description schema are not additional
measurements and need not be invented or duplicated.

Under section 8.2, at least one of physical core count and vCPU count is
required; physical core count is already disclosed. Submitter contact and
system category are optional legacy schema fields, not missing required
section 8.2 hardware fields. The guide's EPYC expected-result table describes
the author's reference system, not this Intel Xeon Platinum 8480C submission.
