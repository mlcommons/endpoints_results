# DeepSeek-R1 benchmark on 8x AMD Instinct MI300X

Benchmark recipe and performance-tuning guidance provided by MangoBoost; serving runtime: vLLM 0.31.0 with ROCm/AITER.

## 1. Set up the environment

Run commands from the benchmark implementation directory containing
`scripts/run_benchmark.sh`, `deepseek_r1_accuracy.yaml`, `deepseek_r1_perf.yaml`,
`aiter_configs/` and `vllm_patch/`. Paths below are relative to that folder.

Client and server run on the same node. Use a separate working copy to preserve existing results:
`run_benchmark.sh` overwrites a point's result folder.

Requirements: Linux, 8 idle MI300X GPUs and a working ROCm host driver, Docker usable by this user,
`rocm-smi`, git, curl, Python 3 with PyYAML, `uv` and `uvx` on PATH, internet access, and about
720 GB for the checkpoint plus about 25 GB for results on local storage.
The script installs client/evaluator dependencies with `uv sync --frozen`.

The measured Azure node used Ubuntu 22.04.5 LTS / kernel 6.8.0-1070-azure,
amdgpu 6.16.13, and 2x Intel(R) Xeon(R) Platinum 8480C. The software image contains
vLLM 0.31.0 and ROCm 7.2.3; the host must already have a compatible GPU driver.

```bash
chmod +x scripts/*.sh
export DATA_DIR=/mnt/resource_nvme
export MODEL_HOST="$DATA_DIR/DeepSeek-R1"
unset ENDPOINTS_DIR CONCURRENCY SERVER ACCURACY DRY_RUN KEEP_SERVER TAG_SUFFIX PROFILE_DIR
unset KV_CACHE_DTYPE NUM_SPEC_TOKENS N_SAMPLES A2A LCB_IMAGE NCCL_TOPO_FILE NCCL_DEBUG NCCL_DEBUG_SUBSYS
unset VLLM_ROCM_USE_AITER_MOE
export N_SAMPLES=4388 KV_CACHE_DTYPE=fp8_e4m3 NUM_SPEC_TOKENS=1 KEEP_SERVER=0
export A2A=mori_high_throughput
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
```

Adjust `DATA_DIR`/`MODEL_HOST` for your storage. Keep this environment for the remaining steps.

## 2. Download the image and model

Pull the image by digest and tag it with the name used by the benchmark script:

```bash
docker pull vllm/vllm-openai-rocm@sha256:749f6f3f944f12af49966ac523c1f8573e4b229594b541954bd5f879b4496b1f
docker tag vllm/vllm-openai-rocm@sha256:749f6f3f944f12af49966ac523c1f8573e4b229594b541954bd5f879b4496b1f vllm/vllm-openai-rocm:v0.31.0
./scripts/download_model.sh
```

The model is `deepseek-ai/DeepSeek-R1` at revision `56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad` (published FP8 weights, served as is).
The helper downloads or repairs the checkpoint and creates `$DATA_DIR/model_verified.txt`.
No Hugging Face token is required.

## 3. Select the topology

On the measured Azure node, use the bundled corrected topology:

```bash
export NCCL_TOPO_FILE="$PWD/rccl_topo.xml"
```

On **another node**, preserve Azure's file before generating a node-specific topology.
The helper leaves existing output untouched when no fix is needed:

```bash
unset NCCL_TOPO_FILE
if [[ -f rccl_topo.xml ]]; then
  mv rccl_topo.xml rccl_topo.azure.xml
fi
./scripts/fix_rccl_topology.sh
if [[ -f rccl_topo.xml ]]; then
  export NCCL_TOPO_FILE="$PWD/rccl_topo.xml"
fi
```

The helper uses all eight idle GPUs. If no topology file is needed, leave `NCCL_TOPO_FILE` unset.
If it fails, stop rather than reuse Azure's topology. The command creates `rccl_topo.azure.xml`
as a backup; it is not an additional input.

## 4. Run the benchmarks

The script downloads the unmodified MLPerf Endpoints client at `8ec2d58`, its 4,388-prompt
dataset, and the evaluator; container images are downloaded when needed.
Templates pin 24 client workers. Each performance command issues one dataset pass.

Run the commands below **one at a time**.
Before each command, check `docker ps` and `rocm-smi --showmemuse --showpids`: all eight GPUs must
be idle, with no workload PIDs and at most 5% VRAM allocated. After a server is removed, wait until
VRAM is released before starting the next point. Busy-GPU exits are not queued.
Do not delete somebody else's containers.

```bash
ACCURACY=1 SERVER=dp8 CONCURRENCY= ./scripts/run_benchmark.sh
ACCURACY=1 SERVER=dp8 CONCURRENCY=2048 ./scripts/run_benchmark.sh
ACCURACY=0 SERVER=dp8 CONCURRENCY=1536 ./scripts/run_benchmark.sh
ACCURACY=0 SERVER=dp8 CONCURRENCY=1024 ./scripts/run_benchmark.sh
ACCURACY=0 SERVER=dp8 CONCURRENCY=512 ./scripts/run_benchmark.sh
ACCURACY=1 SERVER=dp8 CONCURRENCY=192 ./scripts/run_benchmark.sh
ACCURACY=1 SERVER=tp8 CONCURRENCY=45 ./scripts/run_benchmark.sh
ACCURACY=1 SERVER=tp8 CONCURRENCY=32 ./scripts/run_benchmark.sh
```

Empty `CONCURRENCY` means dedicated Offline. Accuracy follows performance on the same server
at the same concurrency. The other three points run performance only.
`scripts/run_pareto.sh` runs this same sequence, reusing matching server launches.
Keep FP8 KV at all eight points; BF16 KV is a different configuration.

Each command writes `results/offline_dp8/` or `results/conc<C>_<SERVER>/`, plus logs in `logs/`.
The exact-match accuracy threshold is 80.5446; check the reported score, since a score failure
does not produce a nonzero shell exit. Low-concurrency points take hours; accuracy adds a pass.
