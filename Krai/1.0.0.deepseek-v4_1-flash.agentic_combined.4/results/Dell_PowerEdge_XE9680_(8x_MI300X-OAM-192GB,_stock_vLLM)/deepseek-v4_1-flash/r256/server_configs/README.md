# C256 server_configs

- Point: concurrency 256, region `high_concurrency`, `--mode both`: performance, inline accuracy and SWE-bench.
- Server: 2x TP4 replicas (GPUs 0-3, 4-7) behind an nginx session router on :8000, no expert parallelism, DSpark k=5 (adaptive verification off), 1839 trajectories; `--max-num-seqs 1024` per replica.
- Image: `vllm/vllm-openai-rocm:nightly-rocm100-5555a2d8f7116b2b4877f66516f4128176cf722a@sha256:e7d4d8643501172acc5e9a6fcc3739680359613c2904ec977cde9e721e798e82` (the public vLLM ROCm nightly, by digest; no kernel or framework patches, no runtime overlays).
- Server instance: started at 2026-10-21T19:26:04Z; served C32-20261021-193305, C40-20261021-233406, C64-20261022-032506, C128-20261022-064407 before this point without a restart or prefix-cache reset.
- Times (UTC): replicas and router healthy, point started at 2026-10-22T10:13:08Z; client started at 2026-10-22T10:13:13Z; client finished at 2026-10-22T16:46:12Z (the client writes `test_started_at: 0`, so these are the wall-clock times); client duration 13473.89 s.
- Gates: inline accuracy 0.5286 (report.txt), full-run OSL 828.7 (result_summary.json), SWE-bench 0.98.

| File | Where it comes from | What it is for |
|---|---|---|
| `provenance.txt` | `run_point.sh`, once the replicas and the router were healthy, before the client started; two lines appended when the client exited | Host, image tag and ID, vLLM/torch/HIP versions, layout, the running container's arguments (`server args`), GPU state, driver, checkpoint revision, dataset SHA-256, client tokenizer check, client commit, start and end times |
| `server_cmd.txt` / `server_config_resolved.yaml` | `serve.sh` (in `src/`) rendering the exact `docker run` it issues for the recorded settings; the same parsed into YAML (image, environment, vLLM arguments) per replica | All vLLM flags and environment for this point; the vLLM arguments equal provenance.txt's `server args` |
| `bench_config_resolved.yaml` | `run_point.sh`: `bench_template.yaml` rendered with this point's concurrency and trajectories | Input to `inference-endpoint benchmark from-config` |
| `model_server_tp4_dp1_nr2_0.startup.log, model_server_tp4_dp1_nr2_1.startup.log` | the startup section of each replica of the server instance that served this point, verbatim from container start (2026-10-21T19:26:04Z) up to the first point that instance served | Launch evidence: vLLM `non-default args` (`max_num_seqs` 1024), weight load, graph capture, KV-cache pool (18,040,351 tokens per replica) |
| `model_server_tp4_dp1_nr2_0.log, model_server_tp4_dp1_nr2_1.log` | stdout/stderr of the 2 vLLM replica containers from this point's start to the client's exit (`docker logs --since`) | Server-side evidence: 10 s engine stats (`Avg generation tput`, `Running`, `GPU KV cache usage`), `SpecDecoding metrics` (DSpark acceptance) |
| `nginx_dp_router.conf` / `nginx_dp_router.log` | `start_router.sh`: the router config as launched (`split_clients` on `X-Session-ID`) and its per-request log (time, session, replica, status, request time) for this point's client window | Request routing; every benchmark request's HTTP status |
| `net_baseline_s.txt` | `run_point.sh`: 20 sequential `GET /health` through the router before the client | §2.1.1 measured baseline latency |

The client's own outputs are one level up: `config.yaml`, `report.txt`, `performance/result_summary.json`, `accuracy/`, `scores.json`, `swe_bench_results.json`, `swe_bench_runs/`.
