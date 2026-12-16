# Software disclosure: DeepSeek-R1 on 8x AMD Instinct MI300X

| Component | Version |
|---|---|
| Serving framework | vLLM 0.31.0 (image vllm/vllm-openai-rocm@sha256:749f6f3f944f12af49966ac523c1f8573e4b229594b541954bd5f879b4496b1f). `SERVER=dp8` mounts two vLLM source patches over the image's files (`src/vllm/vllm_patch/`, see below); `SERVER=tp8` runs the image unpatched |
| Benchmark recipe and tuning guidance | Benchmark recipe and performance-tuning guidance provided by MangoBoost; serving runtime: vLLM 0.31.0 with ROCm/AITER. |
| Accelerator software | ROCm 7.2.3 (in the vLLM image) |
| GPU driver | amdgpu 6.16.13 |
| Operating system | Ubuntu 22.04.5 LTS (kernel 6.8.0-1070-azure) |
| Power accounting | MLC Estimated Power; CPU default from Appendix D.2. CPU 350 W/socket; MI300X 750 W/GPU from AMD specification. Not measured wall power |
| Benchmark client | mlcommons/endpoints at commit 8ec2d58, unmodified |
| Client workers | 24; explicitly pinned in the packaged templates, matching the measured resolved configurations |
| Model | deepseek-ai/DeepSeek-R1 at revision 56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad, as published (FP8 e4m3 block-scaled weights); no weight transformation |
| Server layouts (per point, see its `system_desc.json`) | `SERVER=dp8`: attention data-parallel x8 + expert parallel x8 on the 8 GPUs, one 8-GPU replica (TP1 EP8 DP1). `SERVER=tp8`: tensor parallel x8 (TP8 EP1 DP1) |
| vLLM serve arguments, `SERVER=dp8` | `/model --served-model-name deepseek-ai/DeepSeek-R1 --port 8000 --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel --all2all-backend mori_high_throughput --kv-cache-dtype fp8_e4m3 --block-size 64 --gpu-memory-utilization 0.95 --max-num-batched-tokens 16384 --speculative-config.method=mtp --speculative-config.num_speculative_tokens=1 --compilation-config.cudagraph_mode=FULL_DECODE_ONLY --compilation-config.max_cudagraph_capture_size=1152 --trust-remote-code --no-enable-prefix-caching` |
| Server environment, `SERVER=dp8` | `VLLM_ROCM_USE_AITER=1` `VLLM_USE_RUST_FRONTEND=1` `VLLM_ENGINE_READY_TIMEOUT_S=3600` `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=1024` `VLLM_ROCM_USE_AITER_FP8BMM=0` `DSR1_BPRESHUFFLE_SHAPES=7168:16384` `DSR1_MOE_SKIP_PADDING=1`; `src/vllm/aiter_configs/a8w8_blockscale_tuned_gemm_dsr1_tp1.csv` and `a8w8_blockscale_bpreshuffle_tuned_gemm_dsr1_tp1.csv` mounted into AITER's `model_configs/`, and the `src/vllm/vllm_patch/` files over the image's vLLM files |
| vLLM serve arguments, `SERVER=tp8` | `/model --served-model-name deepseek-ai/DeepSeek-R1 --port 8000 --tensor-parallel-size 8 --kv-cache-dtype fp8_e4m3 --block-size 64 --gpu-memory-utilization 0.95 --max-num-batched-tokens 16384 --speculative-config.method=mtp --speculative-config.num_speculative_tokens=1 --compilation-config.cudagraph_mode=FULL_DECODE_ONLY --trust-remote-code --no-enable-prefix-caching` |
| Server environment, `SERVER=tp8` | `VLLM_ROCM_USE_AITER=1` `VLLM_USE_RUST_FRONTEND=1` `VLLM_ENGINE_READY_TIMEOUT_S=3600` |
| AITER GEMM configs (`SERVER=dp8`) | Two CSVs in `src/vllm/aiter_configs/` select MI300X kernels by shape and batch size, including preshuffled o_proj (7168 x 16384). Tuning uses kernel timings, not benchmark dataset content |
| vLLM source patches (`SERVER=dp8`) | `scaled_mm_aiter.py` replaces `vllm/model_executor/kernels/linear/scaled_mm/aiter.py` for load-time o_proj weight preshuffling and AITER preshuffled GEMM. `fused_moe_layer.py` replaces `vllm/model_executor/layers/fused_moe/layer.py` to skip DP/CUDA-graph padding rows. Both files and image-relative diffs are in `src/vllm/vllm_patch/` |
| KV cache | per point (`point.yaml` kv_cache): FP8 e4m3 (fnuz on gfx942) with unit scales, no calibration, unless the point declares otherwise; prefix caching off |
| Speculative decoding | per point (`point.yaml` speculative_decoding): MTP with the model's native MTP head (git-sha1:56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad), greedy verification |
| Batch limit | max_num_seqs 1024 per engine (vLLM 0.31.0 default for GPUs with >= 160 GiB) |
| RCCL topology (`NCCL_TOPO_FILE`) | `src/vllm/rccl_topo.xml`, mounted at `/rccl_topo.xml`: the topology RCCL detected on this node (`scripts/fix_rccl_topology.sh`), with each GPU pair's XGMI link count set to 1. This node reports more than one link per GPU pair, so RCCL overrates the links and plans too few channels; the file only sets each count to 1, as RCCL reads it on bare-metal MI300X |


## Measurement details

- **Power:** Liquid-cooled; 30% facility overhead.
  `(2 x 350 W CPU + 8 x 750 W GPU) x 1.30 = 8.71 kW` provisioned power.
- **Network:** Same-host localhost loopback, zero physical hops. Supplemental TCP echo RTT:
  mean 0.034467987 ms, median 0.033749 ms, P90 0.038971 ms, P99 0.050002 ms.
  Measured October 30, 2026 on kernel `6.8.0-1070-azure`: 1,000 samples after 100 warmup
  samples, 64-byte payload, persistent IPv4 connection with TCP_NODELAY.
  This includes Python processing/scheduling and is not benchmark-time vLLM HTTP latency.
  Method and results: [loopback_baseline.json](loopback_baseline.json).
- **Reporting basis:** Each performance run issued one dataset pass (4,388 requests), with
  client warmup disabled. All seven online points report `insufficient_passes` / `not found`;
  metrics use whole-run `total` fallback, including ramp-up and drain, under
  [Endpoints Rules 4.4](https://github.com/mlcommons/endpoints_policies/blob/main/endpoints_rules.md#44-reporting-basis-steady-state-window).
  No steady-state window or minimum steady-state duration is demonstrated. Dedicated Offline
  uses MaxThroughput, outside the online detector's scope.
- **Duration settings:** No issue-duration floor was configured. Point metadata records
  `min_duration_ms: 0`; `required_min_duration_ms` separately lists the online rules threshold
  (600000 ms at c32, 1200000 ms above c32). The pinned client's configuration field is
  `settings.runtime.min_issue_duration_ms`. Executed configurations are unchanged.

## Per-point configuration

| Points | Layout | MLA BMM and source |
|---|---|---|
| r32, r45 | TP8 EP1 DP1 | Default AITER FP8 MLA BMM; unpatched image |
| r192, r512, r1024, r1536, r2048, r4388 | TP1 EP8 DP1, attention DP8 | BF16 MLA BMM (`VLLM_ROCM_USE_AITER_FP8BMM=0`); mounted patches and AITER tables |

All points use eight GPUs, the same base image, checkpoint, client commit, seed set, FP8 KV,
MTP1, and disabled prefix caching. The layouts use different software/numerical paths.
Accuracy passed at r32, r45, r192, r2048 and Offline on each point's recorded configuration;
these scores do not establish numerical equivalence between layouts.

## Source and launch records

Patch files and image-relative diffs are bundled unchanged. SHA256 values are in
[source_provenance.json](source_provenance.json); exact upstream commit/PR provenance for both
modifications has not been verified.

Original `server_configs/servers.json` records retain `setups_dirty: true`, indicating tracked
setup-repository changes, not changes to the pinned client or container image. Complete
measurement-time Git diffs and per-mount content hashes were not captured.

The source includes the benchmark, disclosure and diagnosis helpers and their dependencies.
`run_pareto.sh` matches the eight README commands. Five points are labeled
`Accuracy + Performance`; the remaining three are `Performance`.
