# Notes for reviewers

DeepSeek-V4.1-Flash agentic, Standardized / Client on Prem, one Dell PowerEdge XE9680 (8x AMD Instinct MI300X OAM 192 GB);
reference client `d3c57f2`, vLLM v0.31.1rc1 nightly `5555a2d8f` (ROCm 10.0.0 stable release) with public AITER/vLLM kernel patches, checkpoint `dba1be0`.

## Parallelism and maximal engagement (§4.5.3)

- Every point uses exactly the node's 8 GPUs, in one layout: two independent TP4 replicas (GPUs 0-3 and 4-7), i.e. TP4 x PP1 x EP1,
  DP2 realised as two vLLM servers behind an nginx session router (`X-Session-ID` -> replica); `A_replica = 4`, `DP = floor(8 / 4) = 2`.
  Maximal engagement at every point.
- Expert parallelism is off by design: on gfx942 vLLM's AITER W4A16 MoE path (the only one that uses the MXFP4 expert weights without
  dequantising them to BF16 at load) does not support EP; with EP vLLM falls back to a slower Triton path.
- `--max-num-seqs 320` at every point. It never binds (at most 256 streams per replica, at C512) and sizes the two persistent
  buffers of patch 012 (DSA candidate-block scores and the sampler's fp32 logits copy, ~2 GiB together per GPU), which vLLM
  counts in its startup memory budget.
- Why our earlier releases (r1.0-r1.2) capped C512: on the unpatched build an engine stalled once it ran more than ~205 sequences.
  Root cause: two per-step tensors that grow with the number of decode rows (the candidate-block scores in the DSA indexer and the
  sampler's fp32 logits copy) were allocated fresh each step; while the batch ramps up each step's copy outgrows every cached block,
  so PyTorch's caching allocator keeps requesting new segments (+21 GiB reserved per GPU at ~250 requests, with live memory flat
  at the startup profile) until the device is full, and the TP group then hangs instead of failing the allocation. Patch 012
  (public PR vllm-project/vllm#63719) takes both tensors from buffers sized at startup; allocation only, the same kernels and
  values. With it, C512 runs uncapped on the same two-TP4 layout as every other point (validation: 268 running on one replica,
  reserved memory flat).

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

- Submission image `krai/vllm-openai-rocm-dsv41:frozen-20261028-ada2334c9f02` (release r2.0), local image ID
  `sha256:31db8ea20a1b34930202f7e3ff908ca684eb4d4835a7668f617f7440a22571f8`, built 2026-10-28T14:53:08Z `FROM`
  `vllm/vllm-openai-rocm@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82`. Its labels
  `org.krai.mlperf.base_digest`, `org.krai.mlperf.patches` (002, 004, 007, 005, 012, 011) and `org.krai.mlperf.overlay_sha` (`ada2334c9f02`) equal
  `src/mi300x_vllm/docker/frozen.lock`, and the 8 overlay files in the image are byte-identical to `src/mi300x_vllm/docker/overlay/`
  (SHA-256 checked file by file, 2026-10-28). Against the r1.2 image (`frozen-20261023-c1fd5fa09d8f`) only three files differ: the two of patch 012 and `rocm_aiter_mla_sparse.py`, which carries 012's hunk and 011's.
- How to read each point's `server_configs/provenance.txt`: `image_digest: none (locally built image: see image_id)` because a locally built image has no registry
  digest (the image ID above identifies it); `patches: none` means no runtime bind-mount overlays (the patches are baked into the image,
  per its labels); `workspace: <commit>[-dirty]` is the commit of the KRAI scripts repository at run time (`-dirty`: uncommitted script edits),
  not the serving stack, which the shipped `src/` reproduces.
- `server_cmd.txt` is the exact `docker run` line of each replica, each flag given once; `server_config_resolved.yaml` lists the
  effective values, and each replica log's `non-default args` line confirms them (`max_num_seqs: 320` at every point).
- Dataset `mlperf_agentic_inference_dataset.jsonl`: SHA-256 `1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae`, unchanged.
- KV cache: FP8 `fp8_ds_mla` (vLLM's automatic choice for DeepSeek-V4 MLA on gfx942; `--kv-cache-dtype` is not passed); every replica
  log at every point records "Using DeepSeek's fp8_ds_mla KV cache format".

## Graph capture

vLLM's ROCm default for `DeepseekV41ForCausalLM`: `VLLM_USE_BREAKABLE_CUDAGRAPH=1` with `cudagraph_mode: FULL_AND_PIECEWISE` (the model has no
torch.compile support, so mixed prefill/decode steps are graphed through vLLM's breakable decoder-replay capture; the same mechanism the
H200 reference logs as "Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1"). Measured 2026-10-23 vs FULL_DECODE_ONLY on 2x TP4: +5.7 % client
TPS at C32, +3.5 % at C128, neutral at C256; numerics unchanged.

## Warmup (§6.3)

Each point has a short declared warmup between server start and the client, synthetic only. Each point's `point.yaml`
`warmup` block gives the duration, requests issued and completed, concurrency and data source, and links the retained log.
`scripts/warmup_replicas.py` (in `src/`) sends:
- 1 request through the router (end-to-end path check);
- then on each replica's own port, both replicas in parallel: 12 concurrent requests with prompts of ~256 to ~32k tokens
  (chunked prefill and mixed prefill/decode steps), then 64 concurrent short requests (larger decode batches).

Every prompt is fixed English filler text plus one `read_file` tool definition. No sample comes from the performance or
accuracy dataset. Sampling is the benchmark's: temperature 1.0, top_p 0.95, thinking, reasoning_effort max.

Why: each replica JIT-compiles 14 Triton kernels on first use. With a single warm request only the replica the router picked
was warm, and the other compiled them under the client's t=0 burst. Every warmup request (port, phase, prompt and completion
tokens, status, times) is in `server_configs/warmup_requests.jsonl`; totals are in `warmup_summary.json`. Requests before
`TEST_STARTED` are not in any reported metric (§6.3.2).

Earlier releases (r1.0-r1.2) declared no warmup. Their preflight did send one synthetic warm chat request (the same tool
prompt, 64 output tokens) through the router before each client, so those declarations understated it by one request per point.

## Speculative decoding (§2.9.4)

DSpark, the native head shipped in `dba1be0`, with the same configuration at every point (`point.yaml`): k=5, probabilistic drafting,
block (lossless) verification, adaptive verification off.

## Kernel patches (§2.9 / §7.2.3)

Six public patches on the serving stack, none touching model weights, sampling or the client (see `docs/software_disclosure.md`):

- MoE (002, 005, 007, AITER; 004, vLLM): a Gluon MXFP4->BF16 dequant kernel for the MoE GEMM on gfx942 (bit-exact against the
  reference dequant; same BF16 MFMA as the stock Triton kernel), tuned launch configs for it, and a padding-size change (128
  instead of 256) that only removes zero columns.
- Memory (012, vLLM): persistent buffers for two per-step tensors (see above); allocation only.
- Sparse MLA decode attention (011, vLLM): the e8m0 KV scales are loaded once per 64 columns and broadcast in registers instead of a
  byte gather that loaded each scale 64 times (bit-exact), and the kernel walks 16 KV tokens per split-K iteration instead of 32
  on gfx942. The second part changes the online-softmax summation order at bf16 rounding level (max error 7.6e-3 of the row max,
  cosine >= 0.99999997 against the stock kernel on 128 recorded decode calls).

Numerics: drafter acceptance length and inline accuracy match the stock stack within noise (full-length check of 011 + 012 on
TP4, 613 trajectories, 256 concurrent: inline accuracy 53.19 % vs 52.86 % stock, SWE-bench 98.5 % vs 98.0 %, acceptance
length 3.75 vs 3.73); each point's own accuracy is in its `scores.json` and `accuracy/`.

## Tokenization (§2.8)

Server: vLLM `--tokenizer-mode deepseek_v41` with the checkpoint's tokenizer. Client metrics: a byte-identical copy of the
checkpoint's `tokenizer.json` / `tokenizer_config.json` (commit `dba1be0`) plus `chat_template.jinja` from Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` commit `2cba9e42aa026125f3ed06c6d98c1db82f7ca027` (2026-10-01, the commit that added it; byte-identical on `main` as of 2026-10-26), SHA-256 `d959d804d5101b79a49b6ff1bf3c54cd5affa9a5a78c503d925f3090040b31c3` (`tokenizer_name: /tokenizer`).
The approved revision ships no chat template; the stock client downloads this same file from Hugging Face `main` at each run start,
so client behaviour matches the reference exactly. We pinned the identical bytes locally only to avoid the network fetch.
The reference client prints one `apply_chat_template failed ... falling back to whitespace tokenization` warning per run to its
console (one per run): the template raises on a tool-call object without a `function.name`; it affects
the client-side token count of such turns only and is identical for every submitter using this client and template. The client
console log is not one of the submission files; we keep it and can provide it on request.

## Harness notes

The reference client runs in its own container on the same node with a 64 GB `/dev/shm` (it spools `events.jsonl` there; ~13 GB per
1226 trajectories) and `nofile 1048576`; the nginx session router uses `keepalive 512; keepalive_timeout 2s` per upstream so that idle
pooled connections are retired by nginx before vLLM's 5 s uvicorn keep-alive closes them (one such race produced a single 502 on a
C512 attempt in an earlier release, which the client treats as a failed conversation). Every submitted point has
`Total samples failed: 0`, and each point's router keeps a per-request log in `server_configs/nginx_dp_router.log`; every
benchmark request returned 200.

## Event logs

The client's per-event log `events.jsonl` (6.5 GB per 613 trajectories: 6.5 GB at C32-C128, 13 GB at C256/C384, 26 GB at C512) is
not part of the uploaded run folders. Every reported number is in `performance/result_summary.json`, `report.txt`, `scores.json`
and `accuracy/`. The warmup requests are logged per point in `server_configs/warmup_requests.jsonl` (§6.3.2). The seven files are kept unchanged on the
submission host and are available to reviewers on request.

## Known client-side note

The `apply_chat_template` warning above is benchmark-client behaviour, not a modification; nothing in `report.txt`,
`scores.json` or the accuracy files depends on it.
