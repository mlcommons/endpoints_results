# r512 server_configs

- Point: concurrency 512, high concurrency, `--mode both`: performance, inline accuracy and SWE-bench.
- Server: TP2 x DP4, expert parallelism on (EP group = all 8 GPUs), DSpark k=3 (adaptive verification off), 2452 trajectories.
- Times: server ready 2026-11-05 22:22:04 UTC; client started 2026-11-05 22:22:10 UTC (the client writes `test_started_at: 0`, so these are the wall-clock start).
- Optimised settings (`server_config_resolved.yaml`): max-num-batched-tokens 8192, CUDA graphs up to 2048 tokens; `vllm_config.env` turns on FP8 E4M3 MoE activations (`VLLM_HUMMING_INPUT_QUANT_CONFIG`), the BF16 emulation kernel for the MXFP8 linear layers (`VLLM_DISABLED_KERNELS`) and the patched DSA indexer kernels (`GPL_*`).
- Gates: inline accuracy 52.93% (report.txt), full-run OSL 860.5 (result_summary.json), SWE-bench 99.0%.

| File | Where it comes from | What it is for |
|---|---|---|
| `server_config_resolved.yaml` | `prepare_runs.py`: the server config template with this point's values filled in, as launched | All vLLM flags and env for this point, except `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300`, which the harness adds to every run behind the DP router (`docs/network_topology.md`). Defaults not listed are vLLM v0.32.0's, with the custom patch in `src/gentic/src/benchmarking/docker/patches/v0.32.0`. |
| `bench_config_resolved.yaml` | `prepare_runs.py`: the client config template with this point's concurrency and trajectories | Input to `inference-endpoint benchmark from-config`. The client's resolved copy, with its defaults, is `../config.yaml`. |
| `model_server_tp2_dp4_nr1_0.log` | stdout/stderr of the vLLM server container, launch to shutdown | Evidence for the server side; see below. |
| `provenance.txt` | written by `param_search_multireplica_mlperf.sh` once the server is healthy, before the client starts; one line appended after the run | Host and time; each container image's name and local image ID (the registry digests are in `docs/software_disclosure.md`: the images were pushed after the runs); the client tokenizer's `SHA256SUMS` check; the SWE-bench Verified Hugging Face snapshot, before and after the run. Its `nvidia-smi` block reads `No devices were found`: the runs were started as Slurm job steps without a GPU allocation and reach the GPUs through Docker, so the host-side query sees none. The GPU model, driver, power limit and clocks are in `docs/software_disclosure.md`. |
| `net_baseline_s.txt` | same script: 20 sequential `GET /health` requests through the nginx router, before the client starts | §2.1.1 measured baseline latency: seconds per round trip, connection setup included. |

Useful lines in `model_server_tp2_dp4_nr1_0.log`:

- `non-default args:`: the arguments vLLM parsed, including `revision` and `speculative_config`.
- `snapshots/dba1be0…`: the checkpoint revision loaded.
- `[EP Rank r/8] … Local/global number of experts`: expert placement when expert parallelism is on.
- `Capturing CUDA graphs`: engine start-up, finished before the server reported healthy (time above).
- `Avg prompt tput … Avg generation tput … GPU KV cache used`: 10 s server throughput and KV usage.
- `SpecDecoding metrics`: 10 s speculative-decoding acceptance (DSpark points).

Not in this directory:

- The nginx config is `src/gentic/src/benchmarking/configs/nginx_dp_router.conf`, rendered with an equal `split_clients` share per DP rank.
- The client's own outputs are one level up: `config.yaml`, `report.txt`, `performance/result_summary.json`, and `accuracy/`. The client's per-event log (`events.jsonl`, several GB per point) is not part of the upload; it is kept with the run's results and is available on request.
- To reproduce this point, see `src/gentic/README.md`: `uv run benchmarking mlperf --config server_config_resolved.yaml bench_config_resolved.yaml --image wongcannan/vllm-v0.32.0-patched-nsys-withsrc:v1.0`.
