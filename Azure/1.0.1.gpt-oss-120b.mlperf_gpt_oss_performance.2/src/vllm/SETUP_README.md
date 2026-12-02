# GPT-OSS-120B on 8x MI300X (MLPerf Endpoints v1.0)

## Requirements

- 1 node with 8x MI300X (all GPUs idle)
- Docker (usable by your user without sudo), git, python3, curl, wget,
  [uv](https://docs.astral.sh/uv/), and internet access
- ~250 GB free disk for `$DATA_DIR` (local disk recommended), plus ~30 GB in this folder for results

## Setup

Choose where to store the model, datasets and quantized checkpoint (~250 GB):

```bash
export DATA_DIR=/path/to/disk    # if unset, defaults to ./data
export HF_TOKEN=hf_...           # Hugging Face token for the accuracy runs; accept the GPQA terms at
                                 # https://huggingface.co/datasets/Idavidrein/gpqa first
```

## 1. Quantization

Quantizes `openai/gpt-oss-120b` to a Quark fp8 checkpoint (MoE experts and attention in fp8),
calibrated on the full MLPerf calibration set.

```bash
./scripts/quantize_fp8.sh
```

The script downloads the model and the MLPerf calibration set from MLCommons into `$DATA_DIR`,
then quantizes. It takes about 2 hours, depending on download speed.

When the log (`logs/quantize_fp8_<timestamp>.log`) ends with `VERIFY OK`, the checkpoint is ready
in `$DATA_DIR/gpt-oss-120b-w-fp8-a-fp8-attn-fp8/`.

## 2. Offline benchmark

MLPerf Endpoints v1.0 requires an Offline data point, with an accuracy run on the same servers right
after the performance run. This step produces both.

Runs one vLLM server per GPU (8 servers) and sends them 38,376 requests from the MLPerf performance
dataset (6 passes over its 6,396 prompts) with the MLPerf Endpoints client, then the accuracy
datasets: AIME25 (8 repeats), GPQA Diamond (5 repeats) and LiveCodeBench (3 repeats).

```bash
ACCURACY=1 ./scripts/run_benchmark.sh
```

The script downloads the MLPerf performance dataset into `$DATA_DIR`, the MLPerf Endpoints client
and the accuracy datasets, starts the servers with the checkpoint from step 1, runs the benchmark,
and shuts the servers down. LiveCodeBench answers are scored in a separate, locked-down container,
which the script builds the first time. The whole run takes about 2 hours (longer the first time,
while Docker pulls the vLLM image).

At the end the script prints the performance metrics and the score of each dataset. The full
results are in `results/offline_8x_tp1/`, with the accuracy scores in
`results/offline_8x_tp1/accuracy/accuracy_results.json`.

### Expected result

Our run on single-node 8x MI300X (2x AMD EPYC 9534):

| Metric | Value |
|---|---|
| System throughput | ~36,000 tokens/s |
| Interactivity | 1.75 tokens/s per user |
| QPS | 25.92 |
| Duration | 1,480 s |

| AIME25 | GPQA | LiveCodeBench | Average |
|---|---|---|---|
| 0.808 | 0.731 | 0.855 | 0.8351 |

The MLPerf accuracy target is 99% of 83.13%, i.e. an `Average (sample-weighted)` of at least
0.8230. Sampling uses temperature 1.0, so scores vary by about ±1 point between runs.

## 3. Pareto sweep (fixed-concurrency points)

Besides the Offline point, a submission needs 7 distinct fixed-concurrency points: one in each of
the Ultra Low, Low, Medium and High concurrency regions, plus 3 points of your choice. The regions
are derived from the lowest point (C_min) and the highest point (C_max). With C_min = 32 and
C_max = 4096 they are: Ultra Low 1–32, Low 33–48, Medium 49–287, High 288–4096.

`CONCURRENCY=<C>` runs a fixed-concurrency point instead of Offline. `TP` sets the tensor
parallelism of each vLLM server: `TP=8` runs one server on all 8 GPUs (faster per user at low
concurrency), `TP=1` runs 8 servers (more total throughput at high concurrency). `N_SAMPLES` is the
number of requests, a multiple of the dataset size (6,396).

The official result of each point is computed over its steady-state window (MLPerf Endpoints v1.0
§4.4). The window must span at least 4 passes over the dataset with stable TPOT, after the ramp-up
at the start is cropped, and its issue-time span must be at least 600 s (concurrency ≤ 32) or
1,200 s (above 32). So every point runs at least 5 passes, and the high-concurrency points, where
a pass takes only ~4–5 minutes, run more.

| Concurrency | Region | `TP` | `N_SAMPLES` | Accuracy run |
|---|---|---|---|---|
| 32 | Ultra Low | 8 | 31,980 (5 passes) | required |
| 48 | Low | 1 | 31,980 (5 passes) | required |
| 128 | Medium | 1 | 31,980 (5 passes) | required |
| 256 | Medium | 1 | 31,980 (5 passes) | — |
| 1024 | High | 1 | 31,980 (5 passes) | — |
| 2048 | High | 1 | 38,376 (6 passes) | — |
| 4096 | High (C_max) | 1 | 44,772 (7 passes) | required |

```bash
ACCURACY=1 CONCURRENCY=32   TP=8 N_SAMPLES=31980 ./scripts/run_benchmark.sh
ACCURACY=1 CONCURRENCY=48   TP=1 N_SAMPLES=31980 ./scripts/run_benchmark.sh
ACCURACY=1 CONCURRENCY=128  TP=1 N_SAMPLES=31980 ./scripts/run_benchmark.sh
           CONCURRENCY=256  TP=1 N_SAMPLES=31980 ./scripts/run_benchmark.sh
           CONCURRENCY=1024 TP=1 N_SAMPLES=31980 ./scripts/run_benchmark.sh
           CONCURRENCY=2048 TP=1 N_SAMPLES=38376 ./scripts/run_benchmark.sh
ACCURACY=1 CONCURRENCY=4096 TP=1 N_SAMPLES=44772 ./scripts/run_benchmark.sh
```

The performance part takes about 3 hours at concurrency 32 and 48, 1–1.5 hours at 128 and 256, and
about 30 minutes from 1024 up. Results go to `results/conc<C>_<servers>x_tp<TP>/` (e.g.
`results/conc32_1x_tp8/`). The client detects the steady-state window during the run and writes
it to `steady_state` in `performance/result_summary.json` (also printed in `report.txt`). Check that
`found` is true, `window.n_super_passes` is at least 4, and the window's span
(`short_window.window_duration_s`) is at least 600 s for concurrency ≤ 32 or 1,200 s above (the
client's own `is_short` check uses 600 s for every concurrency). If not, rerun the point with one or
two more passes.

`./scripts/run_pareto.sh` runs all the points above in a row (about 20 hours in total), waiting for
the GPUs to be released between points, and prints these checks at the end. It stops at a time
limit (default 8 hours), or on Ctrl+C, and removes the servers either way:

```bash
TIME_LIMIT_H=24 ./scripts/run_pareto.sh               # all 7 points
```

For the points marked "required" in the table, MLPerf Endpoints v1.0 requires an accuracy run right
after the performance run, at the same concurrency, so their commands include `ACCURACY=1`. At low
concurrency the accuracy part takes several hours.


### Expected result at concurrency 32

Our run (`TP=8`, 31,980 requests), over the steady-state window (4 passes, 9,451 s):

| Metric | Value |
|---|---|
| System throughput | ~3,760 tokens/s |
| TPS per user (1000 / P90 TPOT) | ~116 tokens/s (P90 TPOT 8.63 ms) |
| P90 TTFT | ~139 ms |
| Accuracy (Average) | 0.8313 |
| Duration (whole run) | 11,837 s |

## 4. Submission files

Hardware detection normally reads GPU names from sysfs. On MI300X SR-IOV nodes
where those names are unavailable, it checks `rocm-smi --showproductname` for
every detected GPU instead. The AMD virtual-function identity must match device
`74b5`, subsystem `74a1` and architecture `gfx942`; unknown or incomplete identities
still fail validation. This fallback is reported as a disclosure warning.

The client writes only results. Before a run folder can be registered with
`endpoints-submission-cli runs create`, it also needs `point.yaml`, `system_desc.json`,
`system_power.json`, `src/` and `documentation/` (MLPerf Endpoints v1.0 §8.1–§8.4).
`scripts/write_disclosures.py` writes them into each run folder. It reads them from the node, the
vLLM image, the run folder and the checkpoint. `scripts/check_bundle.py` then builds the submission
with the submission CLI's own builder and runs the official checker. It uploads nothing.

One-time setup:

```bash
cp site.env.example site.env       # fill in: organization, system name, availability URL
                                   # (and the CPU's TDP, unless it is an AMD EPYC 9534)
python3 -m venv ~/subcli && ~/subcli/bin/pip install -U endpoints-submission-cli   # 1.5.3.0 or newer
```

After the runs, on the node that ran them:

```bash
source site.env
python3 scripts/write_disclosures.py --show | less            # check what was detected
python3 scripts/write_disclosures.py --c-max 4096 results/conc32_1x_tp8 results/conc48_8x_tp1 \
  results/conc128_8x_tp1 results/conc256_8x_tp1 results/conc1024_8x_tp1 results/conc2048_8x_tp1 \
  results/conc4096_8x_tp1
python3 scripts/write_disclosures.py --c-max 4096 results/offline_8x_tp1 --offline dedicated
~/subcli/bin/python scripts/check_bundle.py results/conc*_*x_tp? results/offline_8x_tp1
```

- **Layout per point.** Each point's layout (8 TP1 servers, or 1 TP8 server) comes from its
  `server_configs/servers.json`. `run_benchmark.sh` records that file from the running containers.
  For a run made before that file existed, the script takes each server's arguments and Triton MoE
  config from the run's vLLM server logs in `logs/` (`--logs-dir` for another place). It writes them to
  `server_configs/servers_from_logs.json`, copies the logs to `server_configs/logs/`, and adds the image's
  ID and digest from the image currently present on the node. Those inspected image values do not
  prove the historical container identity; environment and CPU/GPU binding are script-derived.
  Keep `logs/` until the submission is done. Only without logs does it fall back to the folder name,
  with a warning. When amending historical results after a node upgrade, preserve the original
  run-time driver and operating-system disclosures instead of replacing them with current detection.
- **Target cohort.** Set it with `MLPERF_TARGET_COHORT` (default `2026-11-C0`, 4 Nov 2026). Seed set A
  also allows `2026-11-C1` and `2026-12-C0`. The script refuses a cohort that is past, closer than 2
  days, or outside seed set A's window.
- **What the script refuses.** It stops on runs made with patches (`MOE_FUSE`, `EP_FIX`), `SPEC`, `PD`,
  `EP` or client warmup, and on runs that did not use seed set A or whole passes.
- **Re-run for every folder after any change.** Every run folder carries the same copies of the
  scripts, configs and this README under `src/` and `documentation/`, and the builder rejects copies
  that differ. After changing anything in this folder, run `write_disclosures.py` on all the folders
  again.
- **A good check** of all 8 folders ends with `Curve-level errors (...): none` and no `ERROR` line.
  - Expected warnings: `steady-state-basis` on the Offline point, and one `accuracy-gate` note per
    accuracy point.
  - With TP8 at c32, the builder also prints `Runs have inconsistent system_info`. That is expected.
  - Only the parallelism fields of `system_desc.json` may differ between points, and they do.

Then register the runs and dry-run the submission (`--test` for a trial; see the
[submission CLI](https://github.com/mlcommons/endpoints-submission-cli)):

```bash
export PRISM_USER_API_TOKEN=...    # the submitter's PRISM key; the submitter must be covered by the MLCommons CLA
for d in results/conc*_*x_tp? results/offline_8x_tp1; do
  ~/subcli/bin/endpoints-submission-cli runs create --path "$d" --pinned --test
done                               # prints one run ID per folder
~/subcli/bin/endpoints-submission-cli submissions create --division standardized --scenario cop \
  --availability available --run-ids <id> --run-ids <id> ... --dry-run
```

`runs create` uploads the whole run folder, `events.jsonl` included, which is 15–20 GB per point.
