# Notes for reviewers

DeepSeek-V4.1-Flash agentic, Standardized / Client on Prem, one Dell PowerEdge XE9680 (8x AMD Instinct MI300X OAM 192 GB);
reference client `d3c57f2`, the public vLLM v0.31.1rc1 nightly image `5555a2d8f` (ROCm 10.0.0 stable release) by digest, unmodified;
checkpoint `dba1be0`.

This is Krai's stock-software submission: the public serving stack as InferenceX validated it for this model on MI300X,
with no kernel or framework patches. Krai's optimised submission on the same hardware uses the same base image with
public kernel patches and is submitted separately.

## Parallelism and maximal engagement (§4.5.3)

- Every point uses exactly the node's 8 GPUs: two independent TP4 replicas (GPUs 0-3 and 4-7), i.e. TP4 x PP1 x EP1, DP2
  realised as two vLLM servers behind an nginx session router (`X-Session-ID` -> replica); `A_replica = 4`, `DP = floor(8 / 4) = 2`.
- Expert parallelism is off: on gfx942 vLLM's AITER W4A16 MoE path (the only one that uses the MXFP4 expert weights without
  dequantising them to BF16 at load) does not support EP. vLLM's own data-parallel mode (`--data-parallel-size 2`) does not
  start on this build for the same path, so the replicas are two servers behind the router.

## The per-replica request cap at C384 and C512 (§2.2.1, §8.1 `server_configs/`, §8.2 `batch`)

- C32-C256 ran with `--max-num-seqs 1024` (never reached). C384 and C512 ran with `--max-num-seqs 192` per replica. Everything
  else (image, flags, environment, client, dataset, seed set) is identical; each point's `server_configs/README.md` and
  `system_desc.json` (`batch`) state the value used. The §9.1 configuration-consistency check will flag this difference.
- Why: on this build an engine hangs once it runs more than about 205 sequences at a time; the first attempts at C512 and
  C1024 without a cap (22 Oct, not submitted) stalled after a few minutes at 215-220 running sequences per replica. The cause
  is growth of PyTorch's caching allocator's freed-but-cached memory from two per-step tensors that scale with the decode rows
  (the indexer's candidate-block scores in `select_candidate_blocks` and the sampler's FP32 logits copy) until the device is full.
  The proposed fix, vllm-project/vllm#63719, is an open pull request, not merged as of 2026-11-20, and is not part of this stock
  submission. 73c4b6bc's notes describe the same failure by where the workers stall (that allocation in `select_candidate_blocks`);
  see `docs/software_disclosure.md`, "The ~205-sequence engine hang" ([#203](https://github.com/mlcommons/endpoints_submissions/issues/203)). At C384 the cap equals the share each replica would run anyway
  (192 of 384); at C512 about 64 requests per replica queue behind it, which shows in TTFT at that point.
- Results at the two capped points: C384 3,567 tok/s, 8.7 tok/s per user, TTFT median 1.65 s / p90 7.2 s, TPOT median 81 ms;
  C512 3,622 tok/s, 8.6 tok/s per user, TTFT median 27.9 s / p90 43.1 s, TPOT median 83 ms. Both: 0 failed and 0 dropped
  samples, inline accuracy 0.5298 and 0.5315, OSL 828 and 829. Throughput is flat between them because both replicas already run
  at the cap at C384; the extra C512 load only queues. The lower cap also frees memory vLLM reserves per sequence, so the KV
  pool at gpu-memory-utilization 0.9 is 28.5 M tokens per replica at C384/C512 against 18.0 M at C32-C256 (startup logs). The nginx router splits conversations by session hash, not by load, so the
  two replicas' queues differ during the run (replica logs: `Waiting` in the 10 s engine stats).
- C384 and C512 were measured after the other five points, on the same image, flags, client and seed set (§9.1), as separate
  runs; `provenance.txt` records the dates.

## Provisioned power (§4.5.2)

`system_power.json`, component sum for one air-cooled node: 2 x 300 W (Xeon Platinum 8460Y+) + 8 x 750 W (Instinct MI300X OAM)
= 6,600 W major components, + 0.50 x 6,600 W = 3,300 W other components, = 9,900 W, so **9.90 kW** provisioned. No scale-up switch
(the 8 GPUs are joined point to point by xGMI) and no scale-out fabric. Every point uses the whole node, so each point's power is the
full 9.90 kW. System TPS per kW, as the official checker computes it:

| Point | C32 | C40 | C64 | C128 | C256 | C384 | C512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Client TPS | 1695.4 | 1889.3 | 2282.2 | 2879.0 | 3341.1 | 3567.3 | 3621.5 |
| TPS / kW | 171.3 | 190.8 | 230.5 | 290.8 | 337.5 | 360.3 | 365.8 |

## Software availability (§7.2.3)

- **ROCm 10.0.0 is an official AMD stable release, not a nightly.** The vLLM image is a vLLM nightly (§7.2.3: inference servers may be
  "any public commit"), but its accelerator libraries are AMD's stable ROCm 10.0.0. The image's build installs
  `rocm[libraries,devel]==10.0.0` with `--index-url https://stable.repo.amd.com/rocm/whl-next/` (AMD's stable channel) and the nightly
  index only as an extra (`docker history` of `vllm/vllm-openai-rocm@sha256:e7d4d864…`). The nightly index carries only pre-releases
  (`10.3.0a2026102x`), so an exact `==10.0.0` pin can only resolve from the stable index, which lists `rocm 10.0.0` and `10.1.0`.
- **Byte-level check (2026-10-26):** AMD's stable wheel `rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl` (414,668,671 bytes, published
  2026-08-26, SHA-256 `3bf4a72d11aa2a4ee1e90572c73630f937d38c1b7af4dda45b483b54655138a7`) was compared file by file with the one
  installed in this image's layers: all 3,032 payload files have identical SHA-256 hashes (the image adds only the 28 command launchers
  pip generates at install). `torch 2.12.0+rocm10.0.0` likewise exists on the stable index and not on the nightly one.
- **AMD's documentation:** release notes https://rocm.docs.amd.com/en/docs-10.0.0/about/release-notes.html; ROCm TheRock
  `RELEASES.md` (https://github.com/ROCm/TheRock/blob/main/RELEASES.md) lists `https://stable.repo.amd.com/rocm/whl-next/` as the Stable
  channel and states that the `repo.amd.com` layout "starts with ROCm 10.1 nightly releases and ROCm 10.0 stable releases".

## Image provenance

- Image `vllm/vllm-openai-rocm:nightly-rocm100-5555a2d8f7116b2b4877f66516f4128176cf722a`, pulled by digest
  `sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82`, local image ID
  `sha256:9047f7a6e7563b3e0320d826ce8045dd482a4f8743c631faa46e622a77e6dbd4` (every point's `provenance.txt`, `image:` line).
  No overlays or bind mounts other than the checkpoint (`server_cmd.txt`).
- `server_cmd.txt` is the `docker run` command `serve.sh` issues for the point's recorded settings; `provenance.txt`'s
  `server args` line is the running container's argument list, recorded before the client started, and
  `server_config_resolved.yaml` lists the same values one per flag. Each point also ships the startup section of each replica
  of the server instance that served it (`server_configs/model_server_tp4_dp1_nr2_<i>.startup.log`, verbatim from container
  start to the first point that instance served): vLLM's `non-default args` (including `max_num_seqs`), weight load, graph
  capture and the KV-cache pool, which confirm the launch settings independently of `server_cmd.txt`.
- Dataset `mlperf_agentic_inference_dataset.jsonl`: SHA-256 `1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae`, unchanged.
- KV cache: FP8 `fp8_ds_mla` (vLLM's automatic choice for DeepSeek-V4 MLA on gfx942; `--kv-cache-dtype` is not passed).
  Indexer key cache: FP8 (vLLM default; every replica log records "Using FP8 indexer cache for Lightning Indexer."),
  `indexer_sparse_logits` off. Full precision disclosure, including the gfx942 indexer-key encoding note:
  `docs/software_disclosure.md`, "Precision".

## Graph capture

`cudagraph_mode: FULL_DECODE_ONLY` with `VLLM_USE_BREAKABLE_CUDAGRAPH=0` at every point, as in InferenceX's validated
MI300X recipe for this model: decode-only batches replay HIP graphs, mixed prefill/decode steps run eagerly. Bounded SWA
replay is off (`--no-swa-bounded-replay`), also from that recipe; it is also vLLM's default on ROCm, so the flag only restates it.
These settings were not re-tuned for this submission. Krai's kernel submission 73c4b6bc uses `FULL_AND_PIECEWISE` with breakable
graphs and other configuration differences; the full list and an approximate attribution of the gap between the two curves are in
`docs/software_disclosure.md` ([#203](https://github.com/mlcommons/endpoints_submissions/issues/203)).

## Warmup (§6.3)

None. Each point's `point.yaml` `warmup` block declares zero warmup requests and the initialization steps (§6.3.3): both
replicas healthy, router healthy, 20 `GET /health` probes (`net_baseline_s.txt`), then the client.

The points were not each run on a freshly started server. Two server instances (both replicas and the router) served all seven:
the first, started 2026-10-21 19:26 UTC with `--max-num-seqs 1024`, served C32, C40, C64, C128 and C256 in that order; the
second, started 2026-10-26 16:33 UTC with `--max-num-seqs 192`, served C384 and then C512. Between points the servers were not
restarted and the prefix cache was not reset; each point started with both replicas idle and healthy. The client's salt is a
fixed function of conversation and dataset repeat, so each point repeated the previous point's first-turn prompts byte for
byte. The start of every warm point nevertheless matches a cold start, so no cached state from an earlier point was reused:
the first 10 s engine-stats windows of every point show a 0.0% prefix-cache hit rate on both replicas and the same prefill
throughput as the first point of an instance (C32, fresh: 9,272 then 12,362 tok/s; C40, which followed it: 9,268 then
12,366 tok/s), and the hit rate then rises the same way at every point (median ~97%). Each point's `point.yaml` names its instance start
time and the points it followed, and ships that instance's startup logs (above). The replicas' per-point logs
(`model_server_tp4_dp1_nr2_<i>.log`) cover the point itself, from its start to the client's exit.

## Speculative decoding (§2.9.4)

DSpark, the native head shipped in `dba1be0`, with the same configuration at every point (`point.yaml`): k=5, probabilistic drafting,
block (lossless) verification, adaptive verification off, and EAGLE trailing prefix-cache block dropping on. The last is vLLM's
default: the `--speculative-config` in `server_configs/server_cmd.txt` does not pass `disable_eagle_block_drop`, so it is `false`
(DSpark counts as EAGLE-like in vLLM, `SpeculativeConfig.use_eagle()`), and no replica log has vLLM's "block dropping is
disabled" warning. The submitted `point.yaml` files declared `disable_eagle_block_drop: true`, carried over in error from the
template shared with Krai's companion submission, which does pass it; corrected to `false` in review (issue #199). With
dropping on, a prefix-cache hit gives up its last matched block, which is recomputed so that the drafter has its own state for it:
at most one block less reuse per hit, and any effect on drafter acceptance. Outputs are unaffected: verification is lossless.

## Tokenization (§2.8)

Server: vLLM `--tokenizer-mode deepseek_v41` with the checkpoint's tokenizer. Client metrics: a byte-identical copy of the
checkpoint's `tokenizer.json` / `tokenizer_config.json` (commit `dba1be0`) plus `chat_template.jinja` from Hugging Face
`deepseek-ai/DeepSeek-V4.1-Flash` commit `2cba9e42aa026125f3ed06c6d98c1db82f7ca027` (2026-10-01, the commit that added it;
byte-identical on `main` as of 2026-10-27), SHA-256 `d959d804d5101b79a49b6ff1bf3c54cd5affa9a5a78c503d925f3090040b31c3`.
The approved revision ships no chat template; the stock client downloads this same file from Hugging Face `main` at each run start,
so client behaviour matches the reference exactly. We pinned the identical bytes locally only to avoid the network fetch.
The reference client logs one
`apply_chat_template failed ... falling back to whitespace tokenization` warning per run: the template raises on a tool-call
object without a `function.name`; it affects the client-side token count of such turns only and is identical for every
submitter using this client and template.

## Harness notes

The reference client runs from a source checkout on the same node; the nginx router uses `keepalive 512` per upstream with a
2 s keep-alive timeout so that idle pooled connections are retired by nginx before vLLM closes them. Every submitted point has
`Total samples failed: 0`; each point's `server_configs/nginx_dp_router.log` holds the router's per-request statuses for the
point's client window. Sessionless requests in those logs (no `X-Session-ID`) are the health probes of the run scripts and
the SWE-bench agents, not benchmark traffic; non-benchmark requests from other hosts on the lab network, if any, appear there
with 4xx statuses and never reach the client's path.

## Event logs

The client's per-event log `events.jsonl` (6.1 GB at C32, C40 and C64; 13 GB at C128; 19 GB at C256; 25 GB at C384; 31 GB
at C512) is not part of the uploaded run folders. Every reported number is in `performance/result_summary.json`,
`report.txt`, `scores.json` and `accuracy/`. There was no warmup, so there are no warmup request logs (§6.3.2). The seven
files are kept unchanged on the submission host and are available to reviewers on request.

## Known client-side notes

- The `apply_chat_template` warning above is benchmark-client behaviour, not a modification; it appears in the client's
  console log only, and nothing in `report.txt`, `scores.json` or the accuracy files depends on it.
- The reference client at `d3c57f2` writes no `steady_state` block in `result_summary.json`; the reported metrics are
  whole-run, which §4.4 names as the fallback basis. The checker reports this as a warning at every point.
