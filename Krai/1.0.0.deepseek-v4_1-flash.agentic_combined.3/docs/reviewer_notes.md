# Notes for reviewers

DeepSeek-V4.1-Flash agentic, Standardized / Client on Prem, one Dell PowerEdge XE9680 (8x AMD Instinct MI300X OAM 192 GB);
reference client `d3c57f2`, vLLM v0.31.1rc1 nightly `5555a2d8f` (ROCm 10.0.0 stable release) with public AITER/vLLM kernel patches, checkpoint `dba1be0`.
Krai's stock-vLLM submission 758a50bc differs from this one in serving configuration as well as in the kernels; the full list
and an approximate attribution of the gap are in `docs/software_disclosure.md`, "Differences between Krai's two DeepSeek-V4.1-Flash
submissions" ([#203](https://github.com/mlcommons/endpoints_submissions/issues/203)).

## Parallelism and maximal engagement (§4.5.3)

- Every point uses exactly the node's 8 GPUs. C32–C384: two independent TP4 replicas (GPUs 0-3 and 4-7), i.e. TP4 x PP1 x EP1, DP2
  realised as two vLLM servers behind an nginx session router (`X-Session-ID` -> replica); `A_replica = 4`, `DP = floor(8 / 4) = 2`.
  C512: four independent TP2 replicas (GPUs 0-1, 2-3, 4-5, 6-7), TP2 x PP1 x EP1, DP4 behind an HAProxy session router (the H200
  reference's TP2 x DP4 shape); `A_replica = 2`, `DP = floor(8 / 2) = 4`. Maximal engagement at every point.
- Expert parallelism is off by design: on gfx942 vLLM's AITER W4A16 MoE path (the only one that uses the MXFP4 expert weights without
  dequantising them to BF16 at load) does not support EP; with EP vLLM falls back to a slower Triton path.
- Why C512 uses a different layout. On this build a vLLM engine hangs once it runs more than ~205 sequences at a time: the TP
  workers stop answering and the 300 s RPC timeout kills the engine. Reproduced on the stock image and on this one, with the AITER
  custom all-reduce on and off and with a 4096-token budget. Worker stacks place the stall in the sparse-attention indexer's decode
  path, at an allocation in `select_candidate_blocks` (after `rocm_fp8_paged_mqa_logits`). The cause, found on 2026-10-26 after this
  text was first written, is growth of the PyTorch caching allocator's freed-but-cached memory from two per-step tensors that scale
  with the decode rows (those candidate-block scores and the sampler's FP32 logits copy) until the device is full; it is the same
  failure that 758a50bc's notes describe. The proposed fix, vllm-project/vllm#63719, is an open pull request (not merged as of
  2026-11-20) and is not in this submission. An earlier version of this text said the stalled step is always a mixed prefill/decode
  step that fills the token budget; one hang occurred on a pure-decode step. Details: `docs/software_disclosure.md`, "The
  ~205-sequence engine hang" ([#203](https://github.com/mlcommons/endpoints_submissions/issues/203)). At C512, two TP4 replicas would run ~256
  sequences each, so r1.0/r1.1 capped them at `--max-num-seqs 192`: valid, but TTFT was dominated by queueing (median 16.6 s, p90
  22.9 s; 5808 tok/s client TPS, 12.3 tok/s per user). Four TP2 replicas run ~128 sequences each, far below the stall, with no queue.
- C512 settings and why: `--max-num-seqs 192` (never reached, ~128 per replica), `--gpu-memory-utilization 0.95`, and
  `cudagraph_mode: FULL_DECODE_ONLY`. On TP2, FULL_AND_PIECEWISE graph memory halves the KV pool (8.9 M -> 4.8 M tokens per replica);
  the prefix-cache hit rate then falls from ~98 % to 70-87 % and conversations are re-prefilled (-19 % client TPS in a fast run).
  The router balances by load rather than by session hash: the first four-replica full run (2026-10-24, nginx `split_clients`)
  left one replica at ~76 running and another at its cap with up to 89 queued (4839 tok/s, TTFT p99 85 s); with HAProxy's
  `leastconn` + stick table all four replicas run ~123 sequences (fast run: 6442 vs 5848 tok/s on the same layout).
- C512 result: 5476 tok/s client TPS, 11.66 tok/s per user; TTFT median 1.10 s, p90 4.0 s, p99 27.7 s; TPOT median 66.1 ms, p90 101.5 ms,
  p99 175.3 ms; inline accuracy 0.5317, OSL 837.2, SWE-bench 0.99, 0 failed / 0 dropped samples. Against the r1.0/r1.1 2x TP4
  cap-192 point (5808 tok/s, 12.3 tok/s per user, TTFT median 16.6 s, TPOT median 52.7 ms) this trades -5.7 % TPS and -5 %
  interactivity for a 15x lower median TTFT: four TP2 replicas at ~123 sequences generate less per GPU than two TP4 replicas
  held at their 192 cap. The 2x TP4 run stays available on request.

## Provisioned power (§4.5.2)

`system_power.json`, component sum for one air-cooled node: 2 x 300 W (Xeon Platinum 8460Y+) + 8 x 750 W (Instinct MI300X OAM)
= 6,600 W major components, + 0.50 x 6,600 W = 3,300 W other components, = 9,900 W, so **9.90 kW** provisioned. No scale-up switch
(the 8 GPUs are joined point to point by xGMI) and no scale-out fabric. Every point uses the whole node, so each point's power is the
full 9.90 kW. System TPS per kW, as the official checker computes it:

| Point | C32 | C40 | C64 | C128 | C256 | C384 | C512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Client TPS | 2342.2 | 2617.7 | 3242.7 | 4127.7 | 5159.2 | 5489.4 | 5476.4 |
| TPS / kW | 236.6 | 264.4 | 327.5 | 416.9 | 521.1 | 554.5 | 553.2 |

## Software availability (§7.2.3)

- **ROCm 10.0.0 is an official AMD stable release, not a nightly.** The vLLM image is a vLLM nightly (§7.2.3: inference servers may be
  "any public commit"), but its accelerator libraries are AMD's stable ROCm 10.0.0. The base image's build installs
  `rocm[libraries,devel]==10.0.0` with `--index-url https://stable.repo.amd.com/rocm/whl-next/` (AMD's stable channel) and the nightly
  index only as an extra (`docker history` of `vllm/vllm-openai-rocm@sha256:e7d4d864…`). The nightly index carries only pre-releases
  (`10.3.0a2026102x`), so an exact `==10.0.0` pin can only resolve from the stable index, which lists `rocm 10.0.0` and `10.1.0`.
- **Byte-level check (2026-10-26):** AMD's stable wheel `rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl` (414,668,671 bytes, published
  2026-08-26, SHA-256 `3bf4a72d11aa2a4ee1e90572c73630f937d38c1b7af4dda45b483b54655138a7`) was downloaded and its `RECORD` compared with the
  one installed in the submission image: all 3,032 payload files have identical SHA-256 hashes (the image adds only the 28 command
  launchers pip generates at install). `torch 2.12.0+rocm10.0.0` likewise exists on the stable index and not on the nightly one.
- **AMD's documentation:** release notes https://rocm.docs.amd.com/en/docs-10.0.0/about/release-notes.html; ROCm TheRock
  `RELEASES.md` (https://github.com/ROCm/TheRock/blob/main/RELEASES.md) lists `https://stable.repo.amd.com/rocm/whl-next/` as the Stable
  channel and states that the `repo.amd.com` layout "starts with ROCm 10.1 nightly releases and ROCm 10.0 stable releases".
- Earlier drafts of these documents called the container ROCm "10.0 nightly"; that described the vLLM image tag, not ROCm, and is corrected.

## Image provenance

- Submission image `krai/vllm-openai-rocm-dsv41:frozen-20261023-c1fd5fa09d8f`, local image ID
  `sha256:5ab290f2d59835b4d76341207977f7e12ee0cdaea0a2705a3ab7fc611a667cf8`, built 2026-10-23T04:26:21Z `FROM`
  `vllm/vllm-openai-rocm@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82`. Its labels
  `org.krai.mlperf.base_digest`, `org.krai.mlperf.patches` (002, 004, 007, 005) and `org.krai.mlperf.overlay_sha` (`c1fd5fa09d8f`) equal
  `src/mi300x_vllm/docker/frozen.lock`, and the five overlay files in the image are byte-identical to `src/mi300x_vllm/docker/overlay/`
  (SHA-256 checked file by file, 2026-10-26).
- How to read each point's `server_configs/provenance.txt`: `image_digest: unknown` because a locally built image has no registry
  digest (the image ID above identifies it); `patches: none` means no runtime bind-mount code overlays (the patches are baked into the image,
  per its labels; the one other bind mount is the persistent Triton kernel cache, see `docs/software_disclosure.md`); `workspace: 7791694-dirty` is the commit of the KRAI scripts repository with uncommitted script edits at run time,
  not the serving stack, which the shipped `src/` reproduces.
- Each point also has `server_configs/provenance_supplement.txt`, added in review ([#202](https://github.com/mlcommons/endpoints_submissions/issues/202)):
  the image ID, vLLM build, checkpoint revision, dataset SHA-256 and the client tokenizer and client hashes for that point. It was
  written on 2026-11-20, not at run time; each value names its source, either the point's own run-time files or a measurement on
  2026-11-20 of a file or image last modified before the run started.
- `server_cmd.txt` is the exact `docker run` line of each replica. Where it repeats a flag (base flags first, per-point overrides after;
  at C512: `--gpu-memory-utilization`, `--max-num-seqs`, `--compilation-config`), vLLM applies the last occurrence;
  `server_config_resolved.yaml` lists the effective values, and each replica log's `non-default args` line confirms them
  (C512: 0.95, 192, FULL_DECODE_ONLY).
- Dataset `mlperf_agentic_inference_dataset.jsonl`: SHA-256 `1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae`, unchanged.
- KV cache: FP8 `fp8_ds_mla` (vLLM's automatic choice for DeepSeek-V4 MLA on gfx942; `--kv-cache-dtype` is not passed); every replica
  log at every point records "Using DeepSeek's fp8_ds_mla KV cache format". Indexer key cache: FP8 (vLLM default; every
  replica log records "Using FP8 indexer cache for Lightning Indexer."), `indexer_sparse_logits` off. Full precision
  disclosure, including the gfx942 indexer-key encoding note: `docs/software_disclosure.md`, "Precision".

## Graph capture

vLLM's ROCm default for `DeepseekV41ForCausalLM`: `VLLM_USE_BREAKABLE_CUDAGRAPH=1` with `cudagraph_mode: FULL_AND_PIECEWISE` (the model has no
torch.compile support, so mixed prefill/decode steps are graphed through vLLM's breakable decoder-replay capture; the same mechanism the
H200 reference logs as "Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1"). Measured 2026-10-23 vs FULL_DECODE_ONLY on 2x TP4: +5.7 % client
TPS at C32, +3.5 % at C128, neutral at C256; numerics unchanged. C512 (TP2) uses `FULL_DECODE_ONLY` instead, see above.
Krai's stock submission 758a50bc uses `FULL_DECODE_ONLY` with breakable graphs off at every point; this graph mode was not run on
the stock image ([#203](https://github.com/mlcommons/endpoints_submissions/issues/203)).

## Warmup (§6.3)

One synthetic request per point (corrected in review, [#200](https://github.com/mlcommons/endpoints_submissions/issues/200); the original declaration said zero). After all replicas and
the router were healthy and the 20 `GET /health` probes (`net_baseline_s.txt`) had run, the run driver's `scripts/preflight.sh`
(`src/mi300x_vllm/scripts/`) sent one chat completion through the router and then launched the client. The prompt is fixed text, not
drawn from the performance or accuracy dataset (§6.3.1): the user message "Read the file notes.txt and tell me its first line." with
one `read_file` tool definition (297 prompt tokens after the chat template), the benchmark sampling settings (temperature 1.0,
top_p 0.95, thinking, reasoning_effort max) and `max_tokens` 64. At every point it returned one tool call with 61 completion tokens,
in 1.57-1.68 s on replica r0 (C32-C384, nginx) and 0.63 s on replica r2 (C512, HAProxy); the other replicas received no warmup
request. It was a liveness and response-parse check before a multi-hour run; it also JIT-compiles first-use kernels on the one
replica it reaches. Each `point.yaml` `warmup` block declares it: 1 issued, 1 completed, concurrency 1, and `duration_s` from that
request to `TEST_STARTED` (22.7-25.6 s at C32-C384, 44.1 s at C512, nearly all of it client initialization), with the router log line
and the driver output (`server_configs/fast_bench.log`).

Before the servers start, the driver also runs `scripts/prewarm_weights.sh`, which reads any model shard not already in the host
page cache. It sends no request; at every point the shards were already cached (475 / 475 GiB).

## Speculative decoding (§2.9.4)

DSpark, the native head shipped in `dba1be0`, with the same configuration at every point (`point.yaml`): k=5, probabilistic drafting,
block (lossless) verification, adaptive verification off.

## Kernel patches (§2.9 / §7.2.3)

Four public patches on the serving stack, none touching model weights, sampling or the client (see `docs/software_disclosure.md`):
a Gluon MXFP4->BF16 dequant kernel for the MoE GEMM on gfx942 (bit-exact against the reference dequant; same BF16 MFMA as the
stock Triton kernel), tuned launch configs for it, and a padding-size change (128 instead of 256) that only removes zero
columns. Corrected in review ([#201](https://github.com/mlcommons/endpoints_submissions/issues/201)): this said "numerics are
unchanged". Precisely, the dequant is bit-exact. On the frozen image, every routed-expert weight of `dba1be0` reads out through
the shipped kernel bit-identical to the exact dequant (0 mismatches in 4.7 × 10¹² elements; all checkpoint e8m0 scales lie in
115..128, inside the kernel's exact range 2..223). The padding reads out as exactly zero. The MoE block's outputs differ from the
stock Triton kernel's only by FP32 accumulation order (2.8 × 10⁻⁵–1.7 × 10⁻⁴ relative, the same error against an fp32 oracle),
which §2.9.6.2 permits. Evidence: `docs/numerical_equivalence.md`. End to end, the drafter's acceptance length and inline
accuracy match the stock kernel within noise.

## Tokenization (§2.8)

Server: vLLM `--tokenizer-mode deepseek_v41` with the checkpoint's tokenizer. Client metrics: a byte-identical copy of the
checkpoint's `tokenizer.json` / `tokenizer_config.json` (commit `dba1be0`) plus `chat_template.jinja` from Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` commit `2cba9e42aa026125f3ed06c6d98c1db82f7ca027` (2026-10-01, the commit that added it; byte-identical on `main` as of 2026-10-26), SHA-256 `d959d804d5101b79a49b6ff1bf3c54cd5affa9a5a78c503d925f3090040b31c3` (`tokenizer_name: /tokenizer`).
The approved revision ships no chat template; the stock client downloads this same file from Hugging Face `main` at each run start,
so client behaviour matches the reference exactly. We pinned the identical bytes locally only to avoid the network fetch.
The reference client prints one `apply_chat_template failed ... falling back to whitespace tokenization` warning per run to its
console (exactly one at each of the seven points): the template raises on a tool-call object without a `function.name`; it affects
the client-side token count of such turns only and is identical for every submitter using this client and template. The client
console log is not one of the submission files; we keep it and can provide it on request.

## Harness notes

The reference client runs in its own container on the same node with a 64 GB `/dev/shm` (it spools `events.jsonl` there; ~13 GB per
1226 trajectories) and `nofile 1048576`; the nginx session router uses `keepalive 512; keepalive_timeout 2s` per upstream so that idle
pooled connections are retired by nginx before vLLM's 5 s uvicorn keep-alive closes them (one such race produced a single 502 on the
first 2x TP4 C512 attempt, which the client treats as a failed conversation; that attempt was discarded and the point rerun).
The C512 HAProxy router uses `timeout http-keep-alive 2s` for the same reason and `option http-no-delay` (without it, small SSE
chunks waited on Nagle/delayed-ACK: +200 ms to first byte in a mock test; with it, 1 ms, the same as nginx). Every submitted point has
`Total samples failed: 0`; each point's router keeps a per-request log in `server_configs/` (`nginx_dp_router.log` at C32-C384,
`haproxy_router.log` at C512; every benchmark request returned 200).
The C512 log also shows six non-benchmark requests at 08:06-08:07 UTC (3 x 400, 3 x 404: `GET /`, `GET /dndirector` from another
host on the lab network probing port 9000); they never reached the client's path.

## Event logs

The client's per-event log `events.jsonl` (6.5 GB per 613 trajectories: 6.5 GB at C32-C128, 13 GB at C256/C384, 26 GB at C512) is
not part of the uploaded run folders. Every reported number is in `performance/result_summary.json`, `report.txt`, `scores.json`
and `accuracy/`. The one warmup request per point is recorded in the router log and in `server_configs/fast_bench.log` (§6.3.2). The seven files are kept unchanged on the
submission host and are available to reviewers on request.

## Known client-side note

The `apply_chat_template` warning above is benchmark-client behaviour, not a modification; nothing in `report.txt`,
`scores.json` or the accuracy files depends on it.
