# C512 server_configs

- Point: concurrency 512, region `high_concurrency`, `--mode both`: performance, inline accuracy and SWE-bench.
- Server: 2x TP4 replicas (GPUs 0-3, 4-7) behind an nginx session router on :9000, no expert parallelism, DSpark k=5 (adaptive verification off), 2452 trajectories; --max-num-seqs 320 per replica (see docs/reviewer_notes.md).
- Image: krai/vllm-openai-rocm-dsv41:frozen-20261028-ada2334c9f02 (frozen patch stack, see shared/docs/software_disclosure.md).
- Times (UTC): all replicas and the router healthy at 2026-11-01T08:06:49Z; warmup 2026-11-01T08:06:52.133Z to 2026-11-01T08:07:15.384Z (153 synthetic requests, see point.yaml); client started at 2026-11-01T08:07:15Z, TEST_STARTED (its `Starting phase: performance`) at 2026-11-01T08:07:39.692Z (the client writes `test_started_at: 0`, so these are the wall-clock times). Client duration: 7508.40 s.
- Gates: inline accuracy 0.5306 (report.txt), full-run OSL 839.1569254521394 (result_summary.json), SWE-bench 0.98.

| File | Where it comes from | What it is for |
|---|---|---|
| `server_cmd.txt` / `server_config_resolved.yaml` | `scripts/fast_bench.sh`: the exact `docker run` of each replica, and the same parsed into YAML | All vLLM flags and env for this point |
| `bench_config_resolved.yaml` | `scripts/fast_bench.sh`: `templates/bench_config.yaml.template` rendered with this point's concurrency and trajectories | Input to `inference-endpoint benchmark from-config` |
| `model_server_tp4_dp1_nr2_0.log, model_server_tp4_dp1_nr2_1.log` | stdout/stderr of the 2 vLLM replica container(s), launch to shutdown | Server-side evidence (see below) |
| `nginx_dp_router.conf` / `nginx_dp_router.log` | `scripts/fast_bench.sh`: the router config as launched (`split_clients` on `X-Session-ID`) and its per-request log (time, session, replica, status, request time) | Request routing |
| `provenance.txt` | `scripts/fast_bench.sh`, once all servers are healthy, before the client starts | Host, image, patch list, workspace commit, layout |
| `net_baseline_s.txt` | same script: 20 sequential `GET /health` through the router before the client | §2.1.1 measured baseline latency |
| `warmup_requests.jsonl` / `warmup_summary.json` | `scripts/warmup_replicas.py`, after the baseline probes, before the client: one row per warmup request (port, phase, prompt/completion tokens, status, times) | §6.3 declared warmup (153 synthetic requests, 2026-11-01T08:06:52.133Z to 2026-11-01T08:07:15.384Z) |

Useful lines in the server logs: `non-default args:` (parsed vLLM arguments incl. `speculative_config`), `Using 'AITER_TRITON_MXFP4_BF16' Mxfp4 MoE backend`
(the patched MoE path), `Capturing CUDA graphs` / `Application startup complete` (ready), `Avg generation throughput ... Running: ... GPU KV cache usage`
(10 s engine stats), `SpecDecoding metrics` (DSpark acceptance). The client's own outputs are one level up: `config.yaml`, `report.txt`,
`performance/result_summary.json`, `accuracy/`, `scores.json`, `swe_bench_results.json`.
