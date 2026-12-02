# DeepSeek-V4.1-Flash on VR-NVL72_VR-288GB_aarch64x24_vLLM-Dynamo

NVIDIA's submission for one line: DeepSeek-V4.1-Flash on `VR-NVL72_VR-288GB_aarch64x24_vLLM-Dynamo`, at C16, C32, C128, C512, C1024, C1408, C2560, C3072, C6144, C18432.

| Directory | What it holds |
| --- | --- |
| `src/deepseek-v4.1-flash/` | The recipes that reproduce these points, and [how to run them](../src/deepseek-v4.1-flash/README.md). |
| `src/sflow/` | Helpers the recipes call. |
| `results/` | One directory per point, and the system's power description. |

The [software disclosure](software_disclosure.md) lists the software that ran, where it comes from,
and how the client reached the server. The recipes' [README](../src/deepseek-v4.1-flash/README.md) also
says where the benchmark data comes from.

Build the serving image from public sources using
[BUILD.md](../src/deepseek-v4.1-flash/configs/VR-NVL72_VR-288GB_aarch64x24_vLLM-Dynamo/BUILD.md).

## Running the recipes

The recipes are written for a git checkout of NVIDIA's repository: the launchers find the repository
root with `git rev-parse --show-toplevel`, and the workflows refer to `NVIDIA/src/deepseek-v4.1-flash/...` and
`NVIDIA/src/sflow/...`. To run them from this submission, place `src/` as `NVIDIA/src/` in a git checkout
(for example, `git init` an empty folder, copy `src/` to `NVIDIA/src/` and commit), then follow
[the runbook](../src/deepseek-v4.1-flash/README.md). A submission archive may not keep executable bits, and each
point's `run.sh` execs `../run_point.sh`, so restore them after copying: `chmod -R +x NVIDIA/src`.

## Recorded values

Each point's `config.yaml` is the benchmark client's record of the run. Where the client recorded a value
specific to NVIDIA's site (the tokenizer, dataset and report paths, and the server URL), this submission
shows the recipe's expression instead: `${MODEL_PATH}`, `${DATA_PATH}`, `${SFLOW_TASK_OUTPUT_DIR}` and the
workflow's `FRONTEND_URL`. Each site sets these to its own storage and node. Every other value is as the
client recorded it.
