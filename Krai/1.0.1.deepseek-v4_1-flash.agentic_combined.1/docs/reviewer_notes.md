# Notes for reviewers

DeepSeek-V4.1-Flash agentic, Standardized / Client on Prem, one HPE Cray XD670 (8x H200-SXM-141GB);
reference client `d3c57f2`, vLLM v0.32.0 with a custom patch (`docs/software_disclosure.md`), checkpoint `dba1be0`.

## Parallelism and maximal engagement (§4.5.3)

- Every point uses exactly the node's 8 GPUs: TP8 x DP1 at C32-C64 and TP2 x DP4 from C128, with expert parallelism
  over the same 8 GPUs (each GPU holds one eighth of each MoE layer's experts; the server log shows `[EP Rank r/8]`).
- `system_desc.json` declares `tensor_parallel`, `pipeline_parallel` and `data_parallel` (8 / 1 / 1 at C32-C64,
  2 / 1 / 4 from C128) and leaves `expert_parallel` empty. §4.5.3's `A_replica = TP x PP x EP` would count the
  expert-parallel GPUs a second time (TP8 x EP8 = 64; TP2 x EP8 = 16 per replica, 64 with DP4) against the 8
  provisioned; `config_summary` states EP8 at every point. TP x PP x DP = 8 at every point, so every point engages all
  8 provisioned accelerators.

## Per-point serving layout (§9.1 configuration consistency)

The model (`deepseek-ai/DeepSeek-V4.1-Flash@dba1be0`), the endpoint (one OpenAI-compatible endpoint behind the same
nginx router), the software stack (one image, digest in `system_desc.json`) and the seed set (A) are the same at every
point. Only the backend layout over the same 8 GPUs changes, which §8.1 treats as point-specific (`server_configs/`:
"backend configs tuned for THIS concurrency (batch size, max_seq_len, KV cache %, TP/EP/PP)"):

- C32, C40, C64: one engine, TP8 x DP1, EP8. With few requests in flight, each request is served by all 8 GPUs.
- C128 to C1024: four engines, TP2 x DP4, EP8. This layout measured fastest at C >= 128 in our search on this node
  for our v1.0 submission (`061107c7`, same split).

## Warmup (§6.3)

None. Each point's `point.yaml` `warmup` block declares zero warmup requests and the initialization steps (§6.3.3).

## Speculative decoding (§2.9.4)

DSpark, the native head shipped in `dba1be0` (`point.yaml` gives each point's configuration): k=5 at C32-C64 and
k=3 at C128-C1024, probabilistic drafting, block (lossless) verification, adaptive verification off.

## Seeds (§4.6)

Seed set A, adoptable for cohorts 2026-10-C1 to 2026-12-C0; target cohort 2026-12-C0. Every run binds it through
the client configuration's `submission_ref.ruleset` (`mlperf-endpoints-v1.0-2026-10-C1-A`); `config.yaml` shows the
seeds each run used.

## Precision and kernels

The checkpoint's weights are used as published. Two run-time choices are disclosed in `point.yaml` and
`docs/software_disclosure.md`: the MoE expert GEMMs quantize their input activations to FP8 E4M3 (W4A8), and the
FP8 linear layers are dequantized exactly to BF16 at load. Inline accuracy (and SWE-bench at the mandatory points)
of every point is in its `server_configs/README.md`.

## SWE-bench results at the mandatory points

Each mandatory point (r32, r40, r64, r512) carries `swe_bench_results.json`, the SWE-bench service's per-instance
tally behind its `swe_bench` score, byte-identical to the file in the uploaded run. The `swe_bench` entry of
`accuracy_results.json` (and `report.txt`) shows 0 issued, 0 scored and 0.0 s because the reference client does not
issue those requests itself: the SWE-bench service's agent does (the scorer's `SKIP_ENDPOINT_PHASE`).

## Event logs

Each point's `events.jsonl` (the client's per-event log) is not uploaded: Submission Rules §5.5 asks for
log files and metric summaries, which each point's folder carries (`report.txt`, `metrics/`, `performance/`,
`config.yaml`, the server log). The event logs are kept with the runs' results and are available on request.

## Tokenization (§2.8)

- The approved revision `dba1be0` ships no `chat_template.jinja`; the next revision, `2cba9e4`, adds only that file.
- The client therefore uses `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from `2cba9e4`,
  unmodified and vendored with SHA-256 hashes in `src/gentic` (checked at every run, `provenance.txt`). The
  server loads `dba1be0`; on 1,743 real prompts the client's prompt token IDs matched vLLM v0.30.0's encoder exactly.
- vLLM v0.32.0's encoder (`vllm/tokenizers/deepseek_v41_encoding.py`) differs from v0.30.0's only in the numbers
  that reasoning efforts `low` and `high` map to (vLLM #58316). Every request here sends `reasoning_effort: max`
  (`config.yaml`), 100 in both, so the rendered prompts are unchanged. The custom patch does not touch the encoder
  (its checksum is the same in the stock and the optimised image).
