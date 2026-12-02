# DeepSeek-V4.1-Flash — VR NVL72 x24

MLPerf Endpoints agentic inference for `deepseek-ai/DeepSeek-V4.1-Flash` on
`VR-NVL72_VR-288GB_aarch64x24_vLLM-Dynamo`. The point recipes below launch
the serving endpoint and collect results in one Slurm allocation.

Serving-container and SWE-bench image build instructions are in [BUILD.md](BUILD.md).
Model precision and calibration are documented in [calibration.adoc](../../../../docs/calibration.adoc).

## Prerequisites

- An aarch64 VR NVL72 Slurm cluster with four GPUs per node, Pyxis and Enroot.
Each point needs five or six nodes in a single NVLink domain.
- Shared storage mounted at the same absolute paths on login and compute nodes.
- Git, Python 3.12 or newer, and uv on the login node; network access for setup.

The commands below start at the repository root. Replace the example storage
path with a shared directory available on your cluster:

```bash
export REPO_ROOT=$PWD
export MODEL_DIR="$REPO_ROOT/NVIDIA/src/deepseek-v4.1-flash"
export RECIPE_DIR="$MODEL_DIR/configs/VR-NVL72_VR-288GB_aarch64x24_vLLM-Dynamo"
export SCRATCH_DIR=/shared/mlperf
```



## 1. Install nv-sflow and configure the site

Install the launcher revision used by these recipes:

```bash
uv venv --python 3.12 "$REPO_ROOT/.venv"
uv pip install --python "$REPO_ROOT/.venv/bin/python" --prerelease=allow \
  'sflow @ git+https://github.com/NVIDIA/nv-sflow.git@b8afb5b86b3f46d9fa771531990fc7afaefc69b9'
export SFLOW="$REPO_ROOT/.venv/bin/sflow"
```

Edit the shared [slurm_env.yaml](slurm_env.yaml) once for your site. The point
wrappers read these values from YAML; exporting similarly named shell variables
does not override them.


| Setting                            | Value to configure                                                                                                                  |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `WORK_DIR`                         | Absolute repository path (`REPO_ROOT` above)                                                                                        |
| `SCRATCH_DIR`                      | Shared model and data root (`SCRATCH_DIR` above)                                                                                    |
| `VLLM_CONTAINER_IMAGE`             | Serving image built as in [BUILD.md](BUILD.md), preferably `docker://<registry>/<repository>@sha256:<digest>`                       |
| `SWE_IMAGE_REGISTRY`               | Registry/repository prefix of the ARM64 images built as in [BUILD.md](BUILD.md), without `docker://` or a tag                       |
| `DISAGG_CACHE_ROOT`                | Writable directory on shared storage for serving caches                                                                             |
| `SLURM_ACCOUNT`, `SLURM_PARTITION` | Account and aarch64 compute partition                                                                                               |
| `SLURM_EXTRA_ARGS`                 | Site allocation options and node exclusions; adapt `--segment` to your scheduler while keeping each allocation in one NVLink domain |


`MODEL_PATH`, `DATA_PATH`, `CONTAINER_MOUNTS` and `SERVICE_VENV` derive from
these paths; adjust them if your storage layout differs. Use the published
MLCommons Endpoints client image:

```bash
docker pull ghcr.io/mlcommons/endpoints:520eb4d
```

The shared `ENDPOINT_CONTAINER_IMAGE` is
`docker://ghcr.io/mlcommons/endpoints:520eb4d`; Pyxis pulls it for each task.

## 2. Install the model checkpoint

Download the [model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
at the pinned revision:

```bash
mkdir -p "$SCRATCH_DIR/models/DeepSeek-V4.1-Flash"
uvx --from huggingface_hub hf download deepseek-ai/DeepSeek-V4.1-Flash \
  --revision dba1be0a40aa45a94ad051997016db3960a90277 \
  --local-dir "$SCRATCH_DIR/models/DeepSeek-V4.1-Flash"
test -f "$SCRATCH_DIR/models/DeepSeek-V4.1-Flash/config.json"
```



## 3. Install the SWE-bench service once

The four `both` points require the host SWE-bench service. Submit the
[model-level setup script](../../setup_swebench_service.sbatch) on an aarch64
compute node, using your account and partition:

```bash
cd "$MODEL_DIR"
sbatch --account=<account> --partition=<aarch64-partition> \
  setup_swebench_service.sbatch
```

Wait for this job to finish and inspect
`$MODEL_DIR/setup_swebench_service_<job-id>.out` and `.err`.
The script installs the SWE-bench service into
`$MODEL_DIR/swebench_service/.venv`, matching `SERVICE_VENV` in the shared YAML.
This host service installation is separate from the benchmark client container.
The evaluation sandbox images must also be built and available in
`SWE_IMAGE_REGISTRY`; see [BUILD.md](BUILD.md#build-the-arm64-swe-bench-images).

## 4. Download the benchmark datasets



### Agentic performance dataset

Download the dataset from the
[MLCommons dataset instructions](https://github.com/mlcommons/endpoints/tree/main/examples/10_Agentic_Inference#dataset)
and save it under the filename used by every point's `client.yaml`:

```text
${SCRATCH_DIR}/data/agentic_dataset/perf/mlperf_agentic_inference_dataset.jsonl
```

Verify the downloaded file:

```bash
printf '%s  %s\n' \
  1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae \
  "$SCRATCH_DIR/data/agentic_dataset/perf/mlperf_agentic_inference_dataset.jsonl" | sha256sum -c -
```



### SWE-bench Verified cache

Seed the shared Hugging Face cache once from an aarch64 compute-node shell.
The runtime uses this cache in offline mode. Use the service environment from
step 3:

```bash
srun --account=<account> --partition=<aarch64-partition> \
  --nodes=1 --ntasks=1 --exclusive --pty bash

export DATA_PATH="$SCRATCH_DIR/data/agentic_dataset"
export SERVICE_VENV="$MODEL_DIR/swebench_service/.venv"
mkdir -p "$DATA_PATH/dataset_cache"
HF_HOME="$DATA_PATH/dataset_cache" HF_HUB_OFFLINE=0 \
  "$SERVICE_VENV/bin/python" -c \
  'from datasets import load_dataset; load_dataset("princeton-nlp/SWE-bench_Verified", split="test")'
exit
```



## 5. Reproduce a point

Choose a point from the table below and enter its directory. For C16:

```bash
cd "$RECIPE_DIR/point_16"
./run.sh --dry-run
./run.sh --submit
```

`--dry-run` renders and validates the job without requesting an allocation.
`--submit` runs the configured mode. The launcher freezes the recipe inputs and
prints a `run_dir` under `$RECIPE_DIR/run_logs/runs/`. To monitor the run:

```bash
cat <run-dir>/submission_job_id.txt
squeue -j <job-id>
tail -f <run-dir>/slurm_<job-id>.out
```

After completion, locate the client report and evaluation artifacts:

```bash
find <run-dir>/output -type f \
  \( -name report.txt -o -name result_summary.json -o -name status.json \) -print
```

Confirm completed performance samples, inline accuracy and full-run output
sequence lengths in the endpoint report. For `both` points, also confirm all
200 SWE-bench tasks completed without evaluation errors. Apply the
[MLCommons accuracy requirements](https://github.com/mlcommons/endpoints/tree/main/examples/10_Agentic_Inference#accuracy)
and [submission rules](https://github.com/mlcommons/endpoints_policies/blob/main/endpoints_rules.md)
to the collected reports.

## Concurrency points

Every point runs performance with inline accuracy. `both` additionally runs
200 SWE-bench Verified tasks; `perf` skips SWE-bench. C16, C32, C128 and C1024
are the four designated accuracy points. The table describes the configured
runs, rather than completed measurements.


| Concurrency | Point directory             | Topology                            | Mode                            | SWE-bench tasks | Serving GPUs |
| ----------- | --------------------------- | ----------------------------------- | ------------------------------- | --------------- | ------------ |
| 16          | [point_16](point_16/)       | 2 x DEP2 prefill + 1 x DEP16 decode | Performance + accuracy (`both`) | 200             | 20           |
| 32          | [point_32](point_32/)       | 2 x DEP2 prefill + 1 x DEP16 decode | Performance + accuracy (`both`) | 200             | 20           |
| 128         | [point_128](point_128/)     | 2 x DEP2 prefill + 1 x DEP16 decode | Performance + accuracy (`both`) | 200             | 20           |
| 512         | [point_512](point_512/)     | 2 x DEP2 prefill + 1 x DEP16 decode | Performance (`perf`)            | 0               | 20           |
| 1024        | [point_1024](point_1024/)   | 2 x DEP2 prefill + 1 x DEP16 decode | Performance + accuracy (`both`) | 200             | 20           |
| 1408        | [point_1408](point_1408/)   | 4 x DEP2 prefill + 1 x DEP16 decode | Performance (`perf`)            | 0               | 24           |
| 2560        | [point_2560](point_2560/)   | 2 x DEP2 prefill + 1 x DEP16 decode | Performance (`perf`)            | 0               | 20           |
| 3072        | [point_3072](point_3072/)   | 2 x DEP2 prefill + 1 x DEP16 decode | Performance (`perf`)            | 0               | 20           |
| 6144        | [point_6144](point_6144/)   | 4 x DEP2 prefill + 1 x DEP16 decode | Performance (`perf`)            | 0               | 24           |
| 18432       | [point_18432](point_18432/) | 6 x DEP4 aggregated                 | Performance (`perf`)            | 0               | 24           |


Run any other point with the same `./run.sh --dry-run` and `./run.sh --submit`
commands from its directory. Each point's YAML fixes concurrency, dataset
repeats and mode; `NUM_TRAJECTORIES` is derived as `613 * DATASET_REPEATS`.
