# GPT-OSS-120B on GB300 NVL72 x8: TensorRT-LLM + Dynamo

Engine configuration and launch files of the points in
[`results/GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo/gpt-oss-120b/`](../../../../results/GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo/gpt-oss-120b/).
The system is two nodes of one GB300 NVL72 rack, 4 GPUs each; every point allocates both nodes and serves on all 8
GPUs. In the disaggregated points (C=128 to 1024), KV cache that moves between the nodes goes over the rack's
NVLink fabric (NIXL over UCX `cuda_ipc`, TCP excluded): all of it at C=128 (prefill on one node,
decode on the other); at C=256 to 1024 (one prefill worker and three of the six decode ranks on each node), only the
KV for decode ranks on the other node. The system descriptor is
`NVIDIA/systems/GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo.json`.

The line has eleven points, C=16 to 12288, on one software stack; C=12288 is the Offline point. Precision and
calibration are in [`calibration.adoc`](../../../../docs/calibration.adoc).

## Points

TEP4 is a worker with attention tensor parallel 4 and the MoE experts expert-parallel over the same 4 GPUs; DEP*n* is a
decode worker with attention data parallel *n* and the experts expert-parallel over its *n* GPUs. Regions use
`c_min_override` 32.

| C | Region | Topology | Draft length | Passes |
| ---: | --- | --- | ---: | ---: |
| 16 | Ultra-low | 2 aggregated TEP4 workers | 2 | 5 |
| 32 | Ultra-low | 2 aggregated TEP4 workers | 2 | 5 |
| 48 | Low | 2 aggregated TEP4 workers | 2 | 5 |
| 64 | Med | 2 aggregated TEP4 workers | 2 | 6 |
| 128 | Med | 4 TP1 prefill + 1 DEP4 decode | 3 | 10 |
| 256 | Med | 2 TP1 prefill + 1 DEP6 decode | 2 | 17 |
| 512 | Med | 2 TP1 prefill + 1 DEP6 decode | 3 | 26 |
| 1024 | High | 2 TP1 prefill + 1 DEP6 decode | 2 | 30 |
| 3072 | High | 8 aggregated TP1 workers | 1 | 41 |
| 6144 | High | 8 aggregated TP1 workers | 1 | 49 |
| 12288 | High (Offline) | 8 aggregated TP1 workers | 1 | 53 |

Measured files are in each point's `r<C>/` under `results/`.
Their `config.yaml` has placeholders for internal paths, run names and addresses, and `openai/gpt-oss-120b` for the
local model and tokenizer paths; no measured value was changed.

## Runtime stack

| Component | Version |
| --- | --- |
| Model | [`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) at `b5c939de`, MXFP4 as published |
| EAGLE3 draft model | [`nvidia/gpt-oss-120b-Eagle3-long-context`](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-long-context/tree/633caf45f31288cbb70ee237f7c939db707ecc94) at `633caf45` |
| Engine | TensorRT-LLM v1.3.0rc29 + GPT-OSS branch [`feat/gpt-oss_gb300_26.08`](https://github.com/NVIDIA/TensorRT-LLM/tree/feat/gpt-oss_gb300_26.08), commit [`f19ee5a1`](https://github.com/NVIDIA/TensorRT-LLM/commit/f19ee5a1aa889c996b67478d0d0a4885060324cc) |
| FlashInfer | v0.6.18 + 2 commits, branch [`gpt-oss-gb300-endpoints-2026-10`](https://github.com/maiterth/flashinfer/tree/gpt-oss-gb300-endpoints-2026-10), commit [`76a20ecb`](https://github.com/maiterth/flashinfer/commit/76a20ecb0c2b70f93522efbd31d549853254304a) |
| Engine image | built from the two commits above: [Building the engine image](#building-the-engine-image) |
| Serving | [Dynamo 1.4.2](https://github.com/ai-dynamo/dynamo/releases/tag/v1.4.2): frontends from `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.4.2`, the `ai-dynamo` and `ai-dynamo-runtime` 1.4.2 wheels for the workers |
| Benchmark client | [`ghcr.io/mlcommons/endpoints:d3c57f2`](https://github.com/mlcommons/endpoints) |
| LiveCodeBench scorer | `ghcr.io/mlcommons/endpoints:9d749906-livecodebench` |
| Launcher | nv-sflow [`b8afb5b8`](https://github.com/NVIDIA/nv-sflow/tree/b8afb5b86b3f46d9fa771531990fc7afaefc69b9) (0.3.1) |

## Building the engine image

1. TensorRT-LLM at commit `f19ee5a1`, with TensorRT-LLM's own container build (base `nvcr.io/nvidia/pytorch:26.08-py3`)
   for GB300 (SM103):

   ```bash
   git clone https://github.com/NVIDIA/TensorRT-LLM.git && cd TensorRT-LLM
   git checkout f19ee5a1aa889c996b67478d0d0a4885060324cc
   git submodule update --init --recursive && git lfs install && git lfs pull
   make -C docker release_build CUDA_ARCHS="103-real"
   ```

2. In that image, replace the pinned `flashinfer-python` 0.6.18 with the FlashInfer commit of the stack table:

   ```bash
   pip install --no-build-isolation --no-deps "git+https://github.com/maiterth/flashinfer.git@76a20ecb0c2b70f93522efbd31d549853254304a"
   ```

Dynamo 1.4.2 is not part of the image: the workers add its wheels at run time from `DYNAMO_OVERLAY_DIR` (see
[Launching a point](#launching-a-point)), prepared as below.

### Dynamo 1.4.2 for the workers

The workers run Dynamo 1.4.2 from PyPI: `ai-dynamo` 1.4.2 and `ai-dynamo-runtime` 1.4.2 (the aarch64 wheel), plus the
packages below that the engine image lacks. Install them with `--no-deps`, so that no engine package (`tensorrt-llm`,
`torch`, `transformers`, `tokenizers`, `pydantic`, `pydantic-core`, `flashinfer-*`, `nvidia-cutlass-dsl`, `triton`,
`numpy`) is replaced. Run the commands in a container of the engine image, on a host with internet access, so that the
wheels match its Python 3.12 on aarch64.

1. Into a directory (what the measured runs used): set `DYNAMO_OVERLAY_DIR` to a directory on storage every node sees.

   ```bash
   python3 -m pip install --no-deps --only-binary=:all: --target "$DYNAMO_OVERLAY_DIR/python" \
     ai-dynamo==1.4.2 ai-dynamo-runtime==1.4.2 \
     aiohttp==3.14.4 kubernetes==32.0.1 zstandard==0.25.0 yarl==1.25.1 pyyaml==6.0.3 \
     google-auth==2.61.0 requests-oauthlib==2.0.0 oauthlib==4.0.0 durationpy==0.11 pyasn1-modules==0.4.2 pyasn1==0.6.4
   ```

   The workers put `$DYNAMO_OVERLAY_DIR/python` on `PYTHONPATH`.

2. Into the image instead: run the same command without `--target "$DYNAMO_OVERLAY_DIR/python"` and save the container
   as the engine image. `DYNAMO_OVERLAY_DIR` is still required: point it at a directory with an empty `python/` and the
   receipt below.

Either way, write `overlay-receipt.json` into `DYNAMO_OVERLAY_DIR`, in a container of the engine image, so that it
records the engine image's own package versions. Before the weights load, `dynamo/kit/tools/runtime-gate.py`
checks that each package in `protected_distributions` still has the recorded version and does not come from the
overlay, and that Dynamo is 1.4.2; it prints `base_image_sha256`, the SHA-256 of your engine image file (or another
identifier of your image):

```bash
mkdir -p "$DYNAMO_OVERLAY_DIR/python"
python3 - "$DYNAMO_OVERLAY_DIR" "<engine-image-sha256>" <<'PY'
import importlib.metadata as md, json, pathlib, sys
names = ["tensorrt-llm", "torch", "transformers", "tokenizers", "pydantic", "pydantic-core", "flashinfer-python",
         "flashinfer-cubin", "flashinfer-jit-cache", "nvidia-cutlass-dsl", "triton", "numpy"]
protected = {}
for name in names:
    try:
        protected[name] = md.version(name)
    except md.PackageNotFoundError:
        pass
receipt = {"dynamo_version": "1.4.2", "base_image_sha256": sys.argv[2], "protected_distributions": protected}
pathlib.Path(sys.argv[1], "overlay-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
PY
```

## Model and data

Download the model to `MODEL_DIR` and the draft model to `DRAFT_DIR` at the revisions of the stack table
(`hf download <id> --revision <commit> --local-dir <dir>`), on storage every node sees. `DATA_DIR` must hold four
things; compute nodes run offline (`HF_HUB_OFFLINE=1`), so prepare them once on a host with internet access:

| Path under `DATA_DIR` | Contents |
| --- | --- |
| `v4/perf/perf_eval_ref.parquet` | MLCommons GPT-OSS performance set, 6396 prompts, sha256 `be62d3f4a9981e74a3f3c184baeacae7cac7a282c4bb9c01c5542a19f06edf78` |
| `endpoint_accuracy/` | `aime25/aime25.parquet`, `gpqa/diamond/gpqa_diamond.parquet` and `livecodebench/release_v6/livecodebench_release_v6.parquet` as the endpoints client `d3c57f2` generates them; mounted read-only as the client's `dataset_cache/`. GPQA is gated: accept its terms at <https://huggingface.co/datasets/Idavidrein/gpqa> and use a token with access |
| `hf_home/` | Hugging Face cache with the `openai/gpt-oss-120b` tokenizer, which the client loads by hub id (`HF_HOME`) |
| `harmony_cache_gptoss/` | the `openai_harmony` tiktoken vocabulary (`TIKTOKEN_RS_CACHE_DIR`) |

```bash
export DATA_DIR=<gpt-oss-data-dir>
# 1. Performance set (MLCommons); -d places perf/ under v4/
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) \
  -d "$DATA_DIR/v4" https://inference.mlcommons-storage.org/metadata/gpt-oss-data.uri
echo "be62d3f4a9981e74a3f3c184baeacae7cac7a282c4bb9c01c5542a19f06edf78  $DATA_DIR/v4/perf/perf_eval_ref.parquet" \
  | sha256sum -c
# 2. Accuracy sets and tokenizer cache, generated by the client release the points run (Python >= 3.12)
uv venv --python 3.12 endpoints-venv && . endpoints-venv/bin/activate
uv pip install "inference-endpoint @ git+https://github.com/mlcommons/endpoints@d3c57f2eba127c819e5a8fd83101d9e5f4e15fce"
HF_HOME="$DATA_DIR/hf_home" HF_TOKEN=<token> python - <<'PY'
import os
from pathlib import Path
from transformers import AutoTokenizer
from inference_endpoint.dataset_manager.predefined.aime25 import AIME25
from inference_endpoint.dataset_manager.predefined.gpqa import GPQA
from inference_endpoint.dataset_manager.predefined.livecodebench import LiveCodeBench
d = Path(os.environ["DATA_DIR"]) / "endpoint_accuracy"
print(len(AIME25.generate(d)), len(GPQA.generate(d)), len(LiveCodeBench.generate(d)))  # expect 30 198 1055
AutoTokenizer.from_pretrained("openai/gpt-oss-120b")
PY
# 3. Harmony vocabulary, with the model's tools/setup_harmony_cache.sh
CACHE_DIR="$DATA_DIR/harmony_cache_gptoss" bash NVIDIA/src/gpt-oss-120b/tools/setup_harmony_cache.sh
```

## Launching a point

Launch from a checkout on a Slurm login node with Pyxis/Enroot and nv-sflow installed
([installation](https://github.com/NVIDIA/nv-sflow/tree/b8afb5b86b3f46d9fa771531990fc7afaefc69b9); `run_point.sh` runs `sflow`, or
`$SFLOW` if set). Set the variables below, then run `point_<C>/run.sh --dry-run` or `--submit`. It calls
[`run_point.sh`](run_point.sh), which copies the point's files and the shared files into a new run directory under
`RUN_ROOT`, fills their `<...>` placeholders, renders the batch job with `sflow batch` (the job installs nv-sflow
`b8afb5b8` into its own virtual environment) and, with `--submit`, submits it.

| Variable | Value |
| --- | --- |
| `RUN_ROOT` | writable shared directory for run outputs |
| `MODEL_DIR`, `DRAFT_DIR`, `DATA_DIR` | the model, the draft model and the data tree above |
| `ENGINE_IMAGE` | the engine image, a `.sqsh` file or a `docker://` reference |
| `DYNAMO_OVERLAY_DIR` | `python/` with the `ai-dynamo` and `ai-dynamo-runtime` 1.4.2 wheels installed for the engine image's Python, and `overlay-receipt.json` with the engine packages the wheels must leave unchanged (`protected_distributions`), which [`dynamo/kit/tools/runtime-gate.py`](dynamo/kit/tools/runtime-gate.py) checks before the weights load, and the image's `base_image_sha256`, which it prints |
| `DYNAMO_IMAGE` | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.4.2` (etcd, NATS and the frontends) |
| `CLIENT_IMAGE` | `ghcr.io/mlcommons/endpoints:d3c57f2` |
| `SLURM_ACCOUNT`, `SLURM_PARTITION` | the Slurm account and partition |

`point_<C>/` holds:
- `server.yaml`, or `server-ctx.yaml` and `server-gen.yaml`: the TensorRT-LLM engine configuration as served;
- `server-env.yaml`, or `server-env-ctx.yaml` and `server-env-gen.yaml`: the worker environment of each role;
- `gptoss_config.yaml`, `slurm_env.yaml`, `workflow.yaml`: the nv-sflow variables, Slurm backend and workflow;
- `client.yaml`, `endpoint_env.yaml`: the endpoints client configuration and environment;
- `moe-autotuner-cache.json` (C=32, 48, 64, 512 and 1024): seeded MoE GEMM tactics from microbenchmarks with
  synthetic routing, no benchmark data; `run_point.sh` gives the engine a writable copy;
- `run.sh`: the launcher.

Shared by every point: `dynamo/kit/` (worker, frontend and etcd/NATS launch scripts) and
`tools/` (the client task's helpers). The accuracy phase scores LiveCodeBench in the image of the stack
table (`LCB_CONTAINER_IMAGE` in `slurm_env.yaml`; import it as a squashfs file where compute nodes cannot pull from
`ghcr.io`).

Each point's `server-env*.yaml` sets the TensorRT-LLM `f19ee5a1` features it uses; a feature is off unless set.
`TLLM_LPT_SORT` (decode workers at C=128 to 1024) orders the scheduled generation requests by their
committed tokens (prompt plus tokens generated so far).
`TRTLLM_MOE_ENABLE_ALLTOALL_WITHOUT_ALLGATHER` and `speculative_config.allow_advanced_sampling` are set but unused
by this TensorRT-LLM version. Settings stay documented as the points were run and measured.
`host_cache_size` (32 GiB) caps the pinned host memory TensorRT-LLM reserves per worker for its KV cache's host tier,
which it otherwise sizes from the device KV quota.

## Output

`run.sh` prints `run_dir=$RUN_ROOT/gptoss-gb300-x8-c<C>-<random>`. Under `<run_dir>/output/sflow/` are the filled
launch files (`inputs/`, `sbatch.sh`) and the job's directory
`sflow_output/<job-id>-<workflow>-<YYYYMMDD>-<HHMMSS>-<suffix>/`, where `<workflow>` is `dynamo_agg_gptoss` at the
aggregated points and `dynamo_disagg_gptoss` at the disaggregated ones. In it, `endpoint_benchmark/` holds the
client's results: `performance/result_summary.json`, `accuracy/accuracy_results.json`, `report.txt` and the resolved
`config.yaml`. Each worker, frontend and service task has its own directory with its log, and `snapshot_configs/`
holds the engine and client configurations the run used.
