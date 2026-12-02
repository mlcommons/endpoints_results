# Software disclosure (§8.4) — Krai MI300X submission

Every point used this stack. Per-point server flags are in each point's `server_configs/` (`server_cmd.txt`,
`server_config_resolved.yaml`); build and reproduction steps are in `src/mi300x_vllm/README.md`.

| Component | Version |
|---|---|
| Serving framework | vLLM v0.31.1rc1 (nightly build `5555a2d8f7116b2b4877f66516f4128176cf722a`), Python frontend. Base image `vllm/vllm-openai-rocm@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82` (Docker Hub tag `nightly-rocm100-5555a2d8f7116b2b4877f66516f4128176cf722a`, since rotated off Docker Hub as nightly tags are; the digest is the authoritative reference and still pulls anonymously). Submission image `krai/vllm-openai-rocm-dsv41:frozen-20261023-c1fd5fa09d8f`, built `FROM` that digest by `src/mi300x_vllm/docker/Dockerfile` (adds the patch overlay below; nothing else). |
| Kernel / framework patches (public) | `src/mi300x_vllm/patches/`: 002 AITER gfx942 Gluon A16W4 MoE GEMM kernel (v_perm byte-LUT MXFP4 dequant), 005 dequant VALU shave, 007 tuned decode launch configs — all three on one ROCm/aiter branch `hasith/moe-a16w4-gfx942-dequant` @ 5bcb1b634, public PR https://github.com/ROCm/aiter/pull/6908 (v0.1.24.post1 backport used in the image: branch `hasith/moe-a16w4-gfx942-dequant-v0.1.24` @ baa4151bf on the same fork); 004 vLLM MXFP4 intermediate-size padding 128 on gfx942, public PR https://github.com/vllm-project/vllm/pull/63522 (commit e4a237a809). Each patch directory holds `META.yaml` (what/why/measurements), `patch.diff` and the overlay payload. |
| Accelerator libraries (in the vLLM image) | ROCm 10.0.0, AMD stable release (`rocm[libraries,devel]==10.0.0` wheels from AMD's stable index https://stable.repo.amd.com/rocm/whl-next/; release notes https://rocm.docs.amd.com/en/docs-10.0.0/about/release-notes.html; HIP 7.15.26333), PyTorch 2.12.0+rocm10.0.0 (AMD stable index), Triton 3.8.0 (Gluon), AITER 0.1.24.post1 (+ patches above), hipBLASLt, RCCL (image default) |
| GPU driver | amdgpu 6.10.5 (host, ROCm 6.3.2 user space on the host is not used by the benchmark) |
| Firmware | Dell BIOS 2.6.5 (2025-07-11); GPU VBIOS 113-M3000100-103 |
| Operating system | Ubuntu 22.04.5 LTS, kernel 5.15.0-130-generic |
| Container runtime | Docker 29.2.1 (`--privileged --device /dev/kfd --device /dev/dri`, host network, `--ulimit nofile=1048576`) |
| Benchmark client | MLPerf Endpoints reference client, mlcommons/endpoints `d3c57f2eba127c819e5a8fd83101d9e5f4e15fce`, unmodified. Image `wongcannan/mlperf-endpoints:v1.1@sha256:514e6360b981f2f59300a796f84585edaa4c6401dad352b062d4038dd9b32ea4`. Client-side token counting uses the approved checkpoint's tokenizer files (`tokenizer.json`, `tokenizer_config.json`: byte-identical to commit `dba1be0`; `tokenizer_name: /tokenizer`) and `chat_template.jinja` from Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` commit `2cba9e42aa026125f3ed06c6d98c1db82f7ca027` (2026-10-01, the commit that added it; byte-identical on `main` as of 2026-10-26), SHA-256 `d959d804d5101b79a49b6ff1bf3c54cd5affa9a5a78c503d925f3090040b31c3`. The approved revision `dba1be0` ships no chat template, so the stock client fetches this same file from Hugging Face `main` at run start; we pinned a local copy (same bytes) to remove the network dependency. |
| Triton kernel cache | Each replica mounts a persistent host Triton cache: `-v /mnt/llm_data/krai/triton_cache:/root/.triton/cache` (`server_cmd.txt`). It holds compiled kernel binaries only, keyed by kernel source, compile options and target, so it saves JIT time at server start and first use and cannot change what a kernel computes. `TRITON_CACHE_HOST=off scripts/fast_bench.sh …` runs the same configuration from a cold cache. It is not a code overlay: `patches: none` in `provenance.txt` refers to bind-mount code overlays. |
| Router (C512) | HAProxy 3.0.12 (`haproxy:3.0.12-alpine@sha256:e3229153dd6429fc71f8a9a1f1ccbf8dab6962422d7043c81e84dd6a075e90ee`), reverse proxy only: `balance leastconn` + stick table on `X-Session-ID` sends a new conversation to the replica with the fewest in-flight requests and pins it there; `option http-no-delay` (config: `src/mi300x_vllm/scripts/haproxy_router.sh`, as launched: each C512 `server_configs/haproxy_router.cfg`) |
| Router (C32–C384) | nginx 1.27.5, image `nginx:1.27.5-alpine@sha256:65645c7bb6a0661892a8b03b89d0743208a18dd2f3f17a54ef4b76fb8e2f2a10`. The driver launches it by the tag `nginx:1.27-alpine` (`ROUTER_IMAGE` default in `scripts/fast_bench.sh`); on the submission host that tag and `nginx:1.27.5-alpine` are the same, and only, local image (ID `sha256:6769dc3a703c719c1d2756bda113659be28ae16cf0da58dd5fd823d6b9a050ea`, repo digest above, `NGINX_VERSION=1.27.5`), and the 1.27 line ended at 1.27.5. Reverse proxy only: `split_clients` on `X-Session-ID` pins each conversation to one of the two TP4 replicas |
| Dataset | `mlperf_agentic_inference_dataset.jsonl`, 613 trajectories, SHA-256 `1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae` (checked before the runs and again 2026-10-26), unchanged |
| SWE-bench service | `inference_endpoint.evaluation.swebench_service` from the same client checkout, on `127.0.0.1:18080` |

## Precision (§2.7, §2.9.5)

Source: the vLLM code in the submission image (`krai/vllm-openai-rocm-dsv41:frozen-20261023-c1fd5fa09d8f`, vLLM
`0.31.1rc1.dev376+g5555a2d8f`, none of these paths touched by the Krai patches) and the replica logs.

| Part | Precision in force |
|---|---|
| Routed experts | MXFP4 weights (checkpoint), BF16 activations: W4A16 (patched AITER Gluon A16W4 kernel, see above) |
| All other quantized linear layers (attention projections incl. the indexer `wq_b`, shared experts, DSpark draft head) | MXFP8 in the checkpoint (`weight_block_size: [32, 32]`, UE8M0 scales). vLLM selects `EmulationMxfp8LinearKernel` (every replica log: "Using EmulationMxfp8LinearKernel for MXFP8 GEMM"), which dequantizes the weights to BF16 once at load (`VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD`, default on, not overridden) and runs plain BF16 GEMMs. The dequantization is exact (E4M3 x 2^k fits BF16 for every scale code in the checkpoint, 117-128). No activation is quantized to MXFP8 or FP8 at run time on gfx942: vLLM's ROCm MXFP8 attention-output path into `wo_a` is gfx950-only, and AITER's block-FP8 a8w8 path needs 128x128 block-FP8 weights (`weight_scale_inv`), which this checkpoint does not have. |
| MLA KV cache | `fp8_ds_mla` (vLLM default, `--kv-cache-dtype` not passed): FP8 E4M3 with UE8M0 scales. Sliding-window entries use the platform encoding (e4m3fnuz on gfx942); entries of the model's native compressed attention use OCP e4m3fn; the gfx942 readers decode each in its own encoding. No additional KV compression or eviction. |
| Indexer (Lightning Indexer / DSA) key cache | FP8, vLLM default (`attention_config.indexer_kv_dtype` not set, `auto` -> `fp8`; every replica log: "Using FP8 indexer cache for Lightning Indexer."). Per token: 128 FP8 E4M3 values and one power-of-two FP32 scale, `2^ceil(log2(amax/448))`. The reference recipe uses `mxfp4`; vLLM accepts `indexer_kv_dtype='mxfp4'` on ROCm only on CDNA4 (MI350X/MI355X) and rejects it on gfx942. |
| Indexer queries | Quantized at run time to FP8 E4M3 (e4m3fnuz on gfx942), one power-of-two FP32 scale per token and head. |
| `indexer_sparse_logits` | `false` (vLLM default, not set); it requires the `mxfp4` indexer cache. |

**gfx942 indexer-key encoding (unmodified upstream vLLM).** The FP8 indexer key writer
(`vllm/models/deepseek_v41/common/ops/indexer_k_store.py`) encodes keys as OCP e4m3fn (max 448) on every platform. On
gfx942 the readers interpret the bytes as e4m3fnuz: AITER `deepgemm_fp8_paged_mqa_logits` (decode) and
`cp_gather_indexer_k_quant_cache_triton` followed by `fp8_mqa_logits` (prefill). Effects:

- Every finite non-zero key value decodes as exactly 0.5x its encoded value, so every index score is scaled by exactly
  0.5 and the top-k selection is unchanged.
- Byte `0x80` (OCP negative zero, written for negative values that round to zero) decodes as NaN. Both kernels apply the
  ReLU as `maximum(x, 0)` with maxnum semantics, which maps the NaN to 0, so that key scores 0 instead of its true score.
  No NaN reaches the top-k selection or the attention computation.

The same code is in the stock vLLM image; it is not a Krai change. All accuracy results were measured with it in place,
and it changes neither the compute nor the memory traffic.

All components are public ("Available" status, SR §7.2.3): the base image is on Docker Hub by digest, ROCm 10.0.0 is an
official AMD stable release (evidence: `docs/reviewer_notes.md`, "Software availability"), and every code patch is a public pull request against its upstream repository (ROCm/aiter #6908, vllm-project/vllm #63522;
opened 2026-10-25 by Krai Ltd., also recorded in `src/mi300x_vllm/patches/*/META.yaml`); the submission image is reproducible from the Dockerfile and the overlay in `src/`.
Sampling parameters, chat-template flags, tokenizer and client source are the reference ones, unmodified.

## Differences between Krai's two DeepSeek-V4.1-Flash submissions (758a50bc stock, 73c4b6bc kernels)

Added in review ([#203](https://github.com/mlcommons/endpoints_submissions/issues/203)). This section is identical in both
submissions. The two curves differ in **both** the kernels and the serving configuration, so the gap between them is not the
kernels alone. Sources: each point's `server_configs/server_cmd.txt`, the replica logs (vLLM `non-default args` and the
resolved engine config), `docker image inspect` of the base image, and each point's `config.yaml`.

**The same in both:** host `xe9680-3`; base image `vllm/vllm-openai-rocm@sha256:e7d4d864…`; checkpoint `dba1be0`; reference
client `d3c57f2` (758a50bc ran it from a source checkout, 73c4b6bc from `wongcannan/mlperf-endpoints:v1.1`, built from that
commit); dataset; scheduler and dataloader seeds; sampling settings; DSpark k=5 with probabilistic drafting, block
verification and adaptive verification off; `--moe-backend aiter`; no expert parallelism; `--max-num-batched-tokens 8192`;
`--max-cudagraph-capture-size 1024`; `--engram-config {"cpu_offload":true}`; `OMP_NUM_THREADS=1`; two TP4 replicas behind an
nginx `split_clients` router at C32–C256.

**Differences that are in force:**

| | 758a50bc (stock vLLM) | 73c4b6bc (vLLM + Krai MoE kernels) |
|---|---|---|
| Serving image | the base image | the base image + patches 002, 004, 005, 007 (MoE kernel, launch configs, padding) |
| Graph mode | `FULL_DECODE_ONLY`, `VLLM_USE_BREAKABLE_CUDAGRAPH=0`, every point | `FULL_AND_PIECEWISE`, `VLLM_USE_BREAKABLE_CUDAGRAPH=1` at C32–C384; `FULL_DECODE_ONLY` at C512 |
| API frontend | Rust (`VLLM_USE_RUST_FRONTEND=1`) | Python (vLLM default) |
| `disable_eagle_block_drop` | not passed, so `false`: block dropping on ([#199](https://github.com/mlcommons/endpoints_submissions/issues/199)) | `true` |
| Container networking | Docker bridge network, published ports (`-p 8101:8000`, `-p 8102:8000`); `--init`; GPU device nodes listed individually, `--group-add video`, `--cap-add SYS_PTRACE` | `--network host`, `--privileged`, `--device /dev/kfd --device /dev/dri` |
| Server lifecycle | not restarted between points: one instance served C32, C40, C64, C128, C256 (started 2026-10-21 19:26 UTC; C256 began 15 h later); a second served C384, C512 | fresh replicas and router for every point |
| Before the client | 20 `GET /health` probes | 20 `GET /health` probes, then one warmup request ([#200](https://github.com/mlcommons/endpoints_submissions/issues/200)); model shards pre-read into the host page cache (already cached at every point) |
| Triton kernel cache | none | persistent host cache mounted ([#202](https://github.com/mlcommons/endpoints_submissions/issues/202)); start-up JIT time only |
| C384 | 2× TP4, `--max-num-seqs 192` per replica (both replicas at the cap; median 186 running) | 2× TP4, `--max-num-seqs 1024` (median 183 running, peak 206) |
| C512 | 2× TP4, `--max-num-seqs 192` (about 64 requests queued per replica), nginx | 4× TP2, `--max-num-seqs 192` (about 123 running per replica), `--gpu-memory-utilization 0.95`, HAProxy `leastconn` + stick table |
| SWE-bench scoring workers | 16 | 32 (accuracy scoring only) |

**Listed differences with no effect.** In each case both servers ran with the same value:

| Setting | Why it has no effect |
|---|---|
| `--max-model-len 1048576` (758a50bc only) | The model default. Both engine configs log `max_seq_len=1048576`. |
| `--no-swa-bounded-replay` (758a50bc only) | Bounded SWA replay is already off on ROCm by default. Every 73c4b6bc replica log records "Prefix-cache SWA replay is off on ROCm". We confirm the reviewer's correction. |
| `--enable-prefix-caching` (73c4b6bc only) | Already the default. Both engine configs log `enable_prefix_caching=True`. |
| `HIP_FORCE_DEV_KERNARG=1`, `SAFETENSORS_FAST_GPU=1` (73c4b6bc only) | Both are `ENV` defaults of the base image (`docker image inspect`), so they were in force in 758a50bc too. |
| `VLLM_ENGINE_READY_TIMEOUT_S`, `AITER_TRITON_LOG_LEVEL`, `PYTHONUNBUFFERED`, `--disable-uvicorn-access-log` | Start-up timeout and logging only. |

**Measured consequences (replica logs).** Mean acceptance length is 3.73–3.76 at every point of both submissions. The
prefix-cache hit rate is a median of 97.4–98.2 % (758a50bc) and 95.3–98.4 % (73c4b6bc). The KV pool per TP4 replica at C32
is 18.0 M tokens (758a50bc) and 20.8 M (73c4b6bc). It was never the limit: peak use was ≤ 45 % in 758a50bc, ≤ 40 % at
73c4b6bc's TP4 points, and 73 % at its TP2 C512.

### Why the stock submission's settings differ

758a50bc was set up by a different Krai engineer with a separate harness (`src/mi300x_vllm_stock`). Its graph settings
(`FULL_DECODE_ONLY`, `VLLM_USE_BREAKABLE_CUDAGRAPH=0`, `--no-swa-bounded-replay`) come from InferenceX's MI300X recipe for
this model. It uses the Rust frontend because the H200 reference does. Its C32–C256 points ran 2026-10-21 to 2026-10-22.
That was before 2026-10-23, when we found, on the patched image, that breakable `FULL_AND_PIECEWISE` graphs work on gfx942.
C384 and C512 (2026-10-26) kept the same flags, so the stock curve has one configuration. **The stock settings were not
re-tuned, and 73c4b6bc's graph mode was never run on the stock image.** 73c4b6bc uses the Python frontend because our notes
at the time said, wrongly, that the Rust frontend was NVIDIA-only. We first measured the Rust frontend on 2026-11-03, after
both submissions were final.

### Approximate attribution of the gap

No new runs were made. The figures come from existing A/B runs and from the replica logs. "Decode rate" is vLLM's generation
throughput per running sequence in the 10 s engine statistics, compared at the same number of running sequences per replica.
It is a server-side figure: it does not depend on the router or the client, and it shows where a factor arises. All figures
are single repetitions with a noise band of roughly ±2–5 %. They are estimates, not a decomposition.

- **C32 (gap 1.38×).**
  - Kernels (image only): ×1.2–1.3. 758a50bc's own harness and flags (Rust frontend, `FULL_DECODE_ONLY`, breakable graphs
    off) were also run on 73c4b6bc's image, in 64-trajectory runs on 2026-10-23. The decode rate at 12–15 running per
    replica was 79.4 tok/s, against 63.9 in 758a50bc's C32 run (×1.24). This comparison also includes the
    `disable_eagle_block_drop` setting. The per-patch A/Bs in each patch's `META.yaml` give ×1.16 by client TPS (002 +7.7 %,
    004 +3.4 %, 007 +3.8 %, 005 +0.5 %) and ×1.27 by per-stream rate.
  - Graph mode: ×1.06. Measured 2026-10-23: +5.7 % client TPS at C32, +3.5 % at C128, 0 % at C256.
  - API frontend: no measurable throughput effect. Same image, same flags, 2026-10-23: the decode rate was 79.3 (Python) and
    79.4 (Rust); client TPS was 2,071 and 2,104 (Python) against 1,946 (Rust), each from one 64-trajectory run. On a later
    image (2026-11-03) client TPS was 1,249 and 1,264 (Python) against 1,255 (Rust).
  - Together, about ×1.3 of the ×1.38. On a log scale, about two thirds of the gap comes from the kernels, about a sixth from
    the graph mode, and the rest is not isolated.

- **C64–C384 (gap 1.42–1.54×).** At these loads the stock image itself ran faster in 73c4b6bc's harness than in 758a50bc's
  run. The comparison uses the same image and the same graph settings (`FULL_DECODE_ONLY`, breakable graphs off), with the
  Python frontend, host networking and a freshly started replica, in 2026-10-21 fast runs of one TP4 replica.

  | Running per replica | 758a50bc, stock image | Stock image, 73c4b6bc's harness | Patch 002 only | 73c4b6bc, full patch set |
  |---|---|---|---|---|
  | ~30 (758a50bc's C64) | 42.2 tok/s | 46.9 (×1.11) | 52.1 | 58.4 (×1.25 over the stock image) |
  | ~120 (758a50bc's C256) | 14.8 tok/s | 19.5 (×1.32) | 21.6 | 22.9 (×1.17 over the stock image) |

  - Kernels and graph mode together: ×1.17–1.25 at these loads. The graph mode contributes nothing at C256.
  - The remaining ×1.1–1.3, growing with load, comes from how 758a50bc's servers ran. We have not isolated its cause.
    Candidates from the table above:
    - the Rust frontend. It made no difference to throughput at 244 running sequences on the 2026-11-03 image: −0.6 %, noise.
    - Docker bridge networking with published ports.
    - the long-lived server instance.
  - One difference is on our side: our stock-image measurement ran one replica with the other four GPUs idle. For 73c4b6bc's
    image, a fast two-replica run and the full run give the same rate at ~120 running (22.9 and 22.9).
  - **At C256–C384, therefore, the kernels account for roughly a third of the gap (log scale). Most of the rest comes from
    the run environment of the stock submission, not from the kernels.**

- **C512.** The layouts differ: capped 2× TP4 against 4× TP2, so the ratio at C512 is not a kernel comparison.
  73c4b6bc's image in 758a50bc's C512 layout (2× TP4, cap 192, nginx, with 73c4b6bc's other flags; run 2026-10-24, not
  submitted) gave 5,808 tok/s, against 3,622 for 758a50bc (×1.60) and 5,476 for the submitted 4× TP2 point.

### The ~205-sequence engine hang: one cause, two descriptions

Both submissions describe the same failure. A TP4 engine running more than about 205 sequences stops: the TP workers stop
answering and the RPC timeout kills the engine. The two texts were written at different stages of the diagnosis:

- **Where it stops** (73c4b6bc's text, from py-spy stacks on 2026-10-25): the ranks sit in the sparse-attention indexer's
  decode path, at the allocation of the candidate-block score tensor in `select_candidate_blocks`, after
  `rocm_fp8_paged_mqa_logits`.
- **Why** (758a50bc's text, from allocator snapshots on 2026-10-26): the PyTorch caching allocator's freed-but-cached memory
  grows. Two per-step tensors whose size scales with the number of decode rows are allocated fresh every step: those
  candidate-block `scores`, and the sampler's FP32 copy of the logits. Each step's copy is larger than the last, so reserved
  memory climbs about 21 GiB per GPU above the peak profiled at start-up until the device is full. The allocation in
  `select_candidate_blocks` then never completes, and the TP group hangs. The step does not need to be a mixed
  prefill/decode step: one hang occurred on a pure-decode step.
- **Fix status:** the proposed fix, [vllm-project/vllm#63719](https://github.com/vllm-project/vllm/pull/63719), takes both
  tensors from persistent buffers. It is an **open pull request, not merged** (status 2026-11-20). Neither submission
  contains it. Both work around the hang by keeping each engine below ~205 running sequences, which is why their C384 and
  C512 configurations differ from the lower points.
