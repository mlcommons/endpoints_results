# Krai MI300X MLPerf Endpoints v1.0 — DeepSeek-V4.1-Flash on 8x AMD Instinct MI300X (vLLM)

Layout: C32–C384 two independent vLLM TP4 replicas (GPUs 0-3, 4-7) behind an nginx session router on :9000; C512 four TP2 replicas
(GPUs 0-1, 2-3, 4-5, 6-7) behind an HAProxy load-aware session router on :9000 (see docs/reviewer_notes.md). The reference client runs on the same node.

## Reproduce a point
1. Build the server image from the pinned base digest: `docker build -t krai/vllm-openai-rocm-dsv41:frozen -f docker/Dockerfile .`
   (`docker/frozen.lock` records the digest, the patch list and the overlay hash; `patches/*/META.yaml` the measurements and PR links).
2. Start the SWE-bench service (`--mode both` points): `python -m swebench_service --host 127.0.0.1 --port 18080 --auth-token $SWEBENCH_SERVICE_AUTH_TOKEN`.
3. Run one point with the same driver used for the submission:
   `IMAGE=krai/vllm-openai-rocm-dsv41:frozen scripts/fast_bench.sh <tag> -c <C> --no-patches --replicas 2
    --template templates/bench_config.yaml.template --mode both|perf --trajectories <613|1226>`  (C32–C384)
   C512: `scripts/full_c512_tp2x4_haproxy_20261025.sh` (the same driver with `ROUTER=haproxy --replicas 4`, `--gpu-memory-utilization 0.95
    --max-num-seqs 192 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`, `--mode both --trajectories 2452`)
   This checks the model shards are in the host page cache (`scripts/prewarm_weights.sh`), starts the replicas (`server_cmd.txt` records
   the exact `docker run`), the router, records `net_baseline_s.txt` and `provenance.txt`, sends one synthetic warmup request through the
   router (`scripts/preflight.sh`, declared in each `point.yaml`), then runs `inference-endpoint benchmark from-config` in
   `wongcannan/mlperf-endpoints:v1.1`. Set `LOG=<file>` for the one-line run summary the driver appends at the end (the default,
   `docs/tp4_experiment_log.md`, is our internal experiment log and is not shipped). Each replica mounts a persistent host Triton
   kernel cache (`TRITON_CACHE_HOST`, default `/mnt/llm_data/krai/triton_cache`); `TRITON_CACHE_HOST=off` runs the same
   configuration from a cold cache.
4. `scripts/finalize_point.sh <run_dir>` writes the submission folder (point.yaml, system files, server_configs/README.md);
   `scripts/verify_submission.py <runs_dir>` checks every gate. `scripts/full_runs_20261021.sh` chains C32–C384 (and the superseded 2x TP4 C512).

Server flags (C32–C384; C512 differs only as listed in step 3, with `--tensor-parallel-size 2`): `--tensor-parallel-size 4 --moe-backend aiter --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
--engram-config '{"cpu_offload":true}' --enable-prefix-caching --speculative-config '{"method":"dspark","num_speculative_tokens":5,...}'
--tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41`, env `VLLM_ROCM_USE_AITER=1
VLLM_ROCM_USE_AITER_MOE=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1 OMP_NUM_THREADS=1` (breakable graphs + FULL_AND_PIECEWISE = vLLM's own ROCm default for this architecture: mixed prefill/decode steps run under graphs). No expert parallelism (see docs/reviewer_notes.md).
