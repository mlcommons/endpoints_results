# gpt-oss-120b on 8x AMD Instinct MI300X with vLLM: how to reproduce each point

This submission uses a serving recipe and optimization code provided by MangoBoost,
adapted for Azure ND MI300X-v5. We thank MangoBoost for these contributions.

Client and servers run on the same node. The setup README is `SETUP_README.md`.

1. **Model.** `scripts/quantize_fp8.sh` builds the FP8 checkpoint from `openai/gpt-oss-120b` with the MLPerf
   calibration set (docs/calibration.adoc).
2. **One point.** `scripts/run_benchmark.sh` starts the vLLM servers (`vllm/vllm-openai-rocm:v0.31.0`), runs the MLPerf Endpoints
   reference client (`https://github.com/mlcommons/endpoints` at `d3c57f2`, unmodified) with
   `configs/gpt_oss_120b_accuracy.yaml` (`--mode both`: performance, then accuracy on the same servers) or
   `configs/gpt_oss_120b_perf.yaml` (performance only), and stops the servers:

   ```bash
   ACCURACY=1 CONCURRENCY=<C> TP=<1|8> N_SAMPLES=<6396 x passes> ./scripts/run_benchmark.sh   # fixed concurrency, with accuracy
              CONCURRENCY=<C> TP=<1|8> N_SAMPLES=<6396 x passes> ./scripts/run_benchmark.sh   # performance only
   ACCURACY=1 ./scripts/run_benchmark.sh                                                        # dedicated Offline run
   ```

   `TP=1` runs 8 servers, one per GPU, each bound to its GPU's NUMA node; `TP=8` runs one server on all 8 GPUs.
3. **Launch evidence.** For these historical points, `server_configs/servers_from_logs.json`
   contains each server's start-up "non-default args" and MoE configuration, with the original logs
   under `server_configs/logs/`. The runs predate the recorder: the sweep started on 2026-10-21
   at 20:08 UTC, recording support was added in commit 5e4f3a2 at 20:43 UTC, and this node pulled
   it on 2026-10-22 at 17:32 UTC, after the measurements. The packaged script includes later
   recording support; it is not the unchanged measurement-time script.
   Environment and GPU/CPU binding are inferred from the launch script, not recorded by Docker.
   The JSON includes the image ID and digest inspected during disclosure generation; those values
   are not contemporaneous proof of the historical container image. Future runs record Docker
   launch details in `server_configs/servers.json`.
4. **Triton MoE configuration.** r32 (TP8, N=360) used built-in default tile sizes.
   Its original server log explicitly reports "Using default MoE config" and that the file
   was absent from both the mounted directory and the installed vLLM configuration directory.
   No tuned N=360 file is supplied. TP1 points used the supplied tuned N=2880 file in `moe_configs/`.
