# gentic: DeepSeek-V4.1-Flash agentic SUT on single-node HPE Cray XD670 (8x H200 SXM), vLLM

Benchmark harness used for KRAI's MLPerf Endpoints DeepSeek-V4.1-Flash agentic submission on vLLM v0.32.0 with a custom patch and tuned flags (`docs/software_disclosure.md`)
(Standardized division, Client on Prem). For each point it starts the vLLM server, an nginx router, the SWE-bench scoring service
and the unmodified MLPerf Endpoints reference client on one node, then collects the results. vLLM v0.32.0 is
built from its public commit with our custom patch (`src/benchmarking/docker/patches/v0.32.0/`) on top; the reference client is
built unmodified from its public commit. The Dockerfiles are in `src/benchmarking/docker/`.

## Setup

Requirements:
- one node with 8x NVIDIA H200 141 GB (SXM);
- Docker (usable without `sudo`), the NVIDIA Container Toolkit and `uv`;
- about 1 TB of storage;
- ports 8000 (router), 9000–9003 (vLLM) and 18080 (SWE-bench service) free. The node is used exclusively.

```bash
# 1. Install the harness anywhere (paths are resolved from the folder it is run from; `pip install pyyaml` also works)
cp -r <submission>/src/gentic $HOME/gentic && cd $HOME/gentic && uv sync

# 2. Data directory for weights, dataset, image caches and results
export GENTIC_DATA_DIR=/path/to/large/storage
mkdir -p $GENTIC_DATA_DIR/hf_cache $GENTIC_DATA_DIR/dataset_cache

# 3. Model weights at the approved revision (stored under $GENTIC_DATA_DIR/hf_cache/hub/)
HF_HOME=$GENTIC_DATA_DIR/hf_cache uvx --from huggingface_hub hf download deepseek-ai/DeepSeek-V4.1-Flash \
  --revision dba1be0a40aa45a94ad051997016db3960a90277

# 4. Dataset, via the MLCommons downloader (creates mlperf_agentic_inference_dataset/ in the current directory)
cd $GENTIC_DATA_DIR/dataset_cache
bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) \
  https://endpoints.mlcommons-storage.org/metadata/mlperf_agentic_inference_dataset.uri
sha256sum mlperf_agentic_inference_dataset/mlperf_agentic_inference_dataset.jsonl
# expected: 1beb24c882122df96571cf11b390acbea388944038bc55c78b891475459014ae
cd $HOME/gentic

# 5. Container images (optional: if skipped, the first run pulls the published tags)
docker login   # SWE-bench pulls about 200 task images from Docker Hub
D=src/benchmarking/docker
docker build -f $D/vllm_server.dockerfile --build-arg VLLM_BASE_TAG=v0.32.0 \
  --build-arg VLLM_COMMIT=5df63a7203cdb9328d824a27b682e77c7b9928be -t wongcannan/vllm-v0.32.0-nsys-withsrc:v1.0 $D
docker build -f $D/vllm_server_patched.dockerfile --build-arg BASE_IMAGE=wongcannan/vllm-v0.32.0-nsys-withsrc:v1.0 \
  --build-arg PATCH_DIR=patches/v0.32.0 -t wongcannan/vllm-v0.32.0-patched-nsys-withsrc:v1.0 $D
docker build -f $D/inference_endpoint.dockerfile -t wongcannan/mlperf-endpoints:v1.1 $D
# build_v032_images.sh is the script that built the submitted images (the same two builds, plus checks
# of the patched files and a manifest); it expects a git checkout
```

Resulting layout of `$GENTIC_DATA_DIR`:

```text
$GENTIC_DATA_DIR/
├── hf_cache/hub/            model weights (step 3); SWE-bench Verified is added by the client
├── dataset_cache/           dataset (step 4)
├── docker_cache/            image tarballs and SWE-bench task images   (created by the first run)
├── root_cache/              vLLM compile caches                        (created by the first run)
└── results/mlperf/          one directory per run, 6.5–52 GB each      (created by the first run)
```

Notes:
- A local image with a matching tag takes precedence over the cache and the registry, so images built in step 5
  are the ones used.
- The run uses the tokenizer, router configuration and pull script of the folder it is started from
  (`$GENTIC_REPO_ROOT`, set by the harness).
- The client container requests 128 GB of shared memory, and vLLM keeps the Engram tables in host memory. The
  submitted runs used nodes with 2 TiB of host memory.
- `HF_TOKEN` is optional. It is passed to the client for the SWE-bench Verified download.

## Reproduce a point

Each point has a server configuration in `src/benchmarking/configs/server_configs/v032/` (`*_v032_opt.yaml`, and `*_c512_*_v032_opt_g2048.yaml` for C512) and a
client configuration in `src/benchmarking/configs/bench_configs/v032/`, pinned to vLLM v0.32.0 (`launch.vllm_pin`).
`--image` names the image the point ran with (without it, the pin selects `vllm/vllm-openai:v0.32.0`), e.g. C512:

```bash
cd $HOME/gentic
C=src/benchmarking/configs
uv run benchmarking mlperf --config $C/server_configs/v032/mlperf_dsv41f_c512_long_endpoints_nvidia_v032_opt_g2048.yaml \
  $C/bench_configs/v032/mlperf_dsv41f_c512_long_endpoints.yaml --image wongcannan/vllm-v0.32.0-patched-nsys-withsrc:v1.0
# without uv: PYTHONPATH=src python3 -m benchmarking.cli mlperf --config ... (needs PyYAML)
```

Each point's `results/<system>/deepseek-v4_1-flash/r<N>/server_configs/` holds the same configurations as resolved
for the run; `--config server_config_resolved.yaml bench_config_resolved.yaml` with the same `--image` works too.

- `--dry-run` prints the run name and the server and client commands without starting anything.
- `prepare_runs.py` derives the run name, report directory, endpoint and concurrency from these files. It
  regenerates the server and client commands of the submitted points exactly, apart from host paths.
- Results are written to `$GENTIC_DATA_DIR/results/mlperf/<run name>/`: `report.txt`,
  `performance/result_summary.json`, `accuracy/accuracy_results.json`, `events.jsonl` and the provenance files.
  The job log is under `engines/` of the harness folder.
- A point takes 2–8.5 h, increasing with concurrency and trajectory count; at the higher concurrencies the client
  finishes tokenizing its metrics after serving ends. Mandatory points add about 30 min of SWE-bench.
- The submitted runs were started as job steps (`srun --overlap`) inside whole-node Slurm allocations, one point
  at a time, with the same `benchmarking mlperf` command. Slurm is not required.

## Contents

```text
gentic/
├── pyproject.toml, uv.lock, .python-version  harness Python environment (uv; PyYAML only): `benchmarking`
├── LICENSE                                    MIT
└── src/
    ├── common/                                paths, platforms and clusters (clusters.yaml), experiment folders
    └── benchmarking/
        ├── cli.py                             entry point: python -m benchmarking.cli mlperf --config <server> <bench>
        ├── prepare_runs.py                    configurations -> run manifest + resolved YAMLs
        ├── docker/
        │   ├── vllm_server.dockerfile         vllm/vllm-openai:v0.32.0 (5df63a72) + Nsight Systems CLI (unused)
        │   ├── vllm_server_patched.dockerfile the image above with patches/v0.32.0/*.patch applied
        │   ├── patches/v0.32.0/               the custom patch, applied in name order
        │   ├── build_v032_images.sh           builds both vLLM images, checks them, writes a manifest
        │   └── inference_endpoint.dockerfile  MLPerf Endpoints client d3c57f2, unmodified, + SWE-bench service
        ├── scripts/
        │   ├── execute_runs.sh                runs each manifest line
        │   ├── param_search_multireplica_mlperf.sh
        │   │                                  one point: vLLM, nginx, SWE-bench service, client, evidence files
        │   ├── docker_pull_w_cache.sh         local image, else cached tarball, else pull and cache
        │   └── build_swebench_image_manifest.py
        │                                      SWE-bench task images to pre-pull
        ├── configs/
        │   ├── nginx_dp_router.conf           router template: pins each X-Session-ID to one DP rank
        │   ├── server_configs/v032/mlperf_dsv41f_c<N>_long_endpoints_nvidia_v032_opt.yaml (C512: *_opt_g2048.yaml)
        │   │                                  each point's server configuration (pinned to v0.32.0)
        │   └── bench_configs/v032/mlperf_dsv41f_c<N>_long_endpoints.yaml
        │                                      each point's client configuration
        └── tokenizers/deepseek-v4.1-flash/    client tokenizer and chat template from the model repository at
                                               2cba9e42 (MIT); SHA256SUMS is verified on every run
```

The authoritative configuration of each point is in that point's `server_configs/`, not in the templates.

## License

MIT License, Copyright (c) 2026 Krai Ltd; see `LICENSE`. This directory is submitted under the MLCommons CLA.
The tokenizer files in `src/benchmarking/tokenizers/deepseek-v4.1-flash/` are DeepSeek's and carry their own
MIT license.
