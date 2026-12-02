# C512 server_configs

- Point: concurrency 512, region `high_concurrency`, `--mode both`: performance, inline accuracy and SWE-bench.
- Server: 4x TP2 replicas (GPUs 0-1, 2-3, 4-5, 6-7) behind an HAProxy session router on :9000, no expert parallelism, DSpark k=5 (adaptive verification off), 2452 trajectories.
- Image: krai/vllm-openai-rocm-dsv41:frozen-20261023-c1fd5fa09d8f (frozen patch stack, see shared/docs/software_disclosure.md).
- Times (UTC): all replicas and the router healthy at 2026-10-25T08:01:37Z; client started at 2026-10-25T08:01:40Z (the client writes `test_started_at: 0`, so these are the wall-clock start times). Client duration: 10218.19 s.
- Warmup (declared in `point.yaml`, corrected in review, [#200](https://github.com/mlcommons/endpoints_submissions/issues/200)): one synthetic chat completion from `scripts/preflight.sh` through the router before the client, routed to replica r2 (GPUs 4-5), 0.626 s, 61 completion tokens; TEST_STARTED (the client's `Starting phase: performance`) at 2026-10-25T08:02:24.129Z, duration_s 44.1.
- Gates: inline accuracy 0.5317 (report.txt), full-run OSL 837.1724256236828 (result_summary.json), SWE-bench 0.99.

| File | Where it comes from | What it is for |
|---|---|---|
| `server_cmd.txt` / `server_config_resolved.yaml` | `scripts/fast_bench.sh`: the exact `docker run` of each replica, and the same parsed into YAML | All vLLM flags and env for this point |
| `bench_config_resolved.yaml` | `scripts/fast_bench.sh`: `templates/bench_config.yaml.template` rendered with this point's concurrency and trajectories | Input to `inference-endpoint benchmark from-config` |
| `model_server_tp2_dp1_nr4_0.log, model_server_tp2_dp1_nr4_1.log, model_server_tp2_dp1_nr4_2.log, model_server_tp2_dp1_nr4_3.log` | stdout/stderr of the 4 vLLM replica container(s), launch to shutdown | Server-side evidence (see below) |
| `haproxy_router.cfg` / `haproxy_router.log` | `scripts/haproxy_router.sh`: the router config as launched (`balance leastconn` + stick table on `X-Session-ID`: a new conversation goes to the replica with the fewest in-flight requests and stays there) and its per-request log (session, replica, status, time) | Request routing |
| `provenance.txt` | `scripts/fast_bench.sh`, once all servers are healthy, before the client starts | Host, image, patch list, workspace commit, layout |
| `provenance_supplement.txt` | written 2026-11-20 in peer review ([#202](https://github.com/mlcommons/endpoints_submissions/issues/202)), not at run time; each value names its source | Image ID, vLLM build, checkpoint revision, dataset SHA-256, tokenizer and client hashes for this point |
| `net_baseline_s.txt` | same script: 20 sequential `GET /health` through the router before the client | §2.1.1 measured baseline latency |
| `fast_bench.log` | the run driver's own log: `scripts/prewarm_weights.sh` and `scripts/preflight.sh` output, server/client start and end times | §6.3.2 warmup record (the one warmup request and its result) |

Useful lines in the server logs: `non-default args:` (parsed vLLM arguments incl. `speculative_config`), `Using 'AITER_TRITON_MXFP4_BF16' Mxfp4 MoE backend`
(the patched MoE path), `Capturing CUDA graphs` / `Application startup complete` (ready), `Avg generation throughput ... Running: ... GPU KV cache usage`
(10 s engine stats), `SpecDecoding metrics` (DSpark acceptance). The client's own outputs are one level up: `config.yaml`, `report.txt`,
`performance/result_summary.json`, `accuracy/`, `scores.json`, `swe_bench_results.json`.
