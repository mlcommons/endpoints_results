# Run GPT-OSS-120B

Every point serves
[openai/gpt-oss-120b at b5c939de](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a),
MXFP4 as published, with TensorRT-LLM behind Dynamo: aggregated workers, or prefill and decode workers,
depending on the point.

## GB300

Points: **C16, C32, C48, C64, C128, C256, C512, C1024, C3072, C6144, C12288**. Every point serves on two four-GPU
GB300 nodes of one NVL72 rack, 8 GPUs. The runbook,
[configs/GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo/README.md](configs/GB300-NVL72_GB300-288GB_aarch64x8_TRTLLM-Dynamo/README.md),
covers the runtime stack, how to build the engine image, the model and data, and how to launch a point
with its `point_<C>/run.sh`.

## Harmony vocabulary

The client needs the `openai_harmony` tiktoken vocabulary available offline on the compute nodes;
[tools/setup_harmony_cache.sh](tools/setup_harmony_cache.sh) populates it.
