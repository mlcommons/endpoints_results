# C64 server_configs

- Point: concurrency 64, region `med_concurrency`, `--mode both`: performance, inline accuracy and SWE-bench.
- Server: 2x TP4 replicas (GPUs 0-3, 4-7) behind an nginx session router on :9000, no expert parallelism, DSpark k=5 (adaptive verification off), 613 trajectories.
- Image: krai/vllm-openai-rocm-dsv41:frozen-20261023-c1fd5fa09d8f (frozen patch stack, see shared/docs/software_disclosure.md).
- Times (UTC): all replicas and the router healthy at 2026-10-23T23:17:06Z; client started at 2026-10-23T23:17:10Z (the client writes `test_started_at: 0`, so these are the wall-clock start times). Client duration: 4754.28 s.
- Warmup (declared in `point.yaml`, corrected in review, [#200](https://github.com/mlcommons/endpoints_submissions/issues/200)): one synthetic chat completion from `scripts/preflight.sh` through the router before the client, routed to replica r0 (GPUs 0-3), 1.595 s, 61 completion tokens; TEST_STARTED (the client's `Starting phase: performance`) at 2026-10-23T23:17:34.166Z, duration_s 25.6.
- Gates: inline accuracy 0.5352 (report.txt), full-run OSL 840.1687987060726 (result_summary.json), SWE-bench 0.98.

| File | Where it comes from | What it is for |
|---|---|---|
| `server_cmd.txt` / `server_config_resolved.yaml` | `scripts/fast_bench.sh`: the exact `docker run` of each replica, and the same parsed into YAML | All vLLM flags and env for this point |
| `bench_config_resolved.yaml` | `scripts/fast_bench.sh`: `templates/bench_config.yaml.template` rendered with this point's concurrency and trajectories | Input to `inference-endpoint benchmark from-config` |
| `model_server_tp4_dp1_nr2_0.log, model_server_tp4_dp1_nr2_1.log` | stdout/stderr of the 2 vLLM replica container(s), launch to shutdown | Server-side evidence (see below) |
| `nginx_dp_router.conf` / `nginx_dp_router.log` | `scripts/fast_bench.sh`: the router config as launched (`split_clients` on `X-Session-ID`) and its per-request log (time, session, replica, status, request time) | Request routing |
| `provenance.txt` | `scripts/fast_bench.sh`, once all servers are healthy, before the client starts | Host, image, patch list, workspace commit, layout |
| `provenance_supplement.txt` | written 2026-11-20 in peer review ([#202](https://github.com/mlcommons/endpoints_submissions/issues/202)), not at run time; each value names its source | Image ID, vLLM build, checkpoint revision, dataset SHA-256, tokenizer and client hashes for this point |
| `net_baseline_s.txt` | same script: 20 sequential `GET /health` through the router before the client | §2.1.1 measured baseline latency |
| `fast_bench.log` | the run driver's own log: `scripts/prewarm_weights.sh` and `scripts/preflight.sh` output, server/client start and end times | §6.3.2 warmup record (the one warmup request and its result) |

Useful lines in the server logs: `non-default args:` (parsed vLLM arguments incl. `speculative_config`), `Using 'AITER_TRITON_MXFP4_BF16' Mxfp4 MoE backend`
(the patched MoE path), `Capturing CUDA graphs` / `Application startup complete` (ready), `Avg generation throughput ... Running: ... GPU KV cache usage`
(10 s engine stats), `SpecDecoding metrics` (DSpark acceptance). The client's own outputs are one level up: `config.yaml`, `report.txt`,
`performance/result_summary.json`, `accuracy/`, `scores.json`, `swe_bench_results.json`.
