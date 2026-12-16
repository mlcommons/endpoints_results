# GPT-OSS-120B on GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo

NVIDIA's submission for one line: GPT-OSS-120B on `GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo`, at C16, C32, C48, C64, C128, C256, C512, C1024, C3072, C6144, C12288.

| Directory | What it holds |
| --- | --- |
| `src/gpt-oss-120b/` | The recipes that reproduce these points, and [how to run them](../src/gpt-oss-120b/README.md). |
| `results/` | One directory per point, and the system's power description. |

The [software disclosure](software_disclosure.md) lists the software that ran, where it comes from,
and how the client reached the server. The recipes' [README](../src/gpt-oss-120b/README.md) also
says where the benchmark data comes from.

## Running the recipes

The recipes are written for a git checkout of NVIDIA's repository: each point's `run.sh` runs the line's
`run_point.sh`, which finds the repository root with `git rev-parse --show-toplevel` and mounts it in the
containers. To run them from this submission, place `src/` as `NVIDIA/src/` in a git checkout (for example,
`git init` an empty folder, copy `src/` to `NVIDIA/src/` and commit), then follow
[the runbook](../src/gpt-oss-120b/configs/GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo/README.md). A submission archive may not keep executable bits,
and each point's `run.sh` execs `../run_point.sh`, so restore them after copying: `chmod -R +x NVIDIA/src`.

## Recorded values

Each point's `config.yaml` is the benchmark client's record of the run, as NVIDIA's repository keeps it: the
values specific to NVIDIA's site already read as placeholders (`<gpt-oss-data-dir>` and `<report-dir>`, and
`<redacted>` for each frontend address, with its port), and the local model and tokenizer paths read
`openai/gpt-oss-120b`, the checkpoint they hold. The build ships it unchanged.
