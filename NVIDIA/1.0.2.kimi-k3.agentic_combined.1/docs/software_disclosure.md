# Software disclosure: Kimi K3 on GB300-NVL72_GB300-288GB_aarch64x48_TRTLLM-Dynamo

## Serving stack

| Component | Version | Source |
| --- | --- | --- |
| TensorRT-LLM | `1.3.0rc25.post1` | Built from the public branch [`feat/k3_26.08`](https://github.com/NVIDIA/TensorRT-LLM/tree/feat/k3_26.08) at commit [`fcf87668`](https://github.com/NVIDIA/TensorRT-LLM/commit/fcf876688469cdd5908488530b304346cfa036be); [container/README.md](../src/kimi-k3/container/README.md) builds that commit |
| Dynamo | `1.6.0.dev20260918` | `ai-dynamo` and `ai-dynamo-runtime` wheels from PyPI; the frontend is rebuilt from [ai-dynamo/dynamo `a9792dbe`](https://github.com/ai-dynamo/dynamo/tree/a9792dbe2402d379232f0aa88eb647cddb78dcab) with [dynamo/kimi-k3.patch](../src/kimi-k3/dynamo/kimi-k3.patch) |
| Model | `nvidia/Kimi-K3-NVFP4` at `b2428a0b` | [Hugging Face](https://huggingface.co/nvidia/Kimi-K3-NVFP4/tree/b2428a0b83a8b712ff2e1a8448a103d4175341f1) |
| Drafter | `RadixArk/Kimi-K3-DSpark` at `3c5bac30` | [Hugging Face](https://huggingface.co/RadixArk/Kimi-K3-DSpark/tree/3c5bac301d9cf392706189d82ed947feca6c2f0f); DSpark speculative decoding on the decode (or aggregated) workers |

## Images

| Role | What ran | What `src/` and `system_desc.json` name |
| --- | --- | --- |
| Serving | NVIDIA's `kimi-k3-dynamo` build, imported to SquashFS; the same image at every point | `kimi-k3-dynamo@sha256:167be6637053ef1201e666d2a9d1bff1bab6b64086f487e359c43b9392772ed5` (tag `20261118`): an Enroot import of this digest holds the same files, byte for byte, as the SquashFS file that ran, except `/etc/rc.local`, which Enroot writes from the image entrypoint (the recipes launch with `--no-container-entrypoint`). [container/README.md](../src/kimi-k3/container/README.md) builds the image from public sources |
| Client | `ghcr.io/mlcommons/endpoints@sha256:1523051b141437b25083924d6428082f435713516eee71c54ae207b393900b2d` (`d3c57f2`) | the same |
| SWE-bench agent and evaluation, at C12, C16, C32 and C1024 | NVIDIA's ARM64 builds of the SWE-bench Verified images | no registry; [build_and_push.py](https://github.com/mlcommons/endpoints/blob/d3c57f2eba127c819e5a8fd83101d9e5f4e15fce/examples/10_Agentic_Inference/build_and_push.py) at `d3c57f2` builds the images (tag `v4.1.0-arm64`) and pushes them to the registry passed as `SWE_IMAGE_REGISTRY` |

## Client and server (rules §2.1.1)

Each point is one Slurm job on the nodes its `point.yaml` lists in `nodes_used`. The benchmark client and
the Dynamo frontend run on the same node, and the client reaches the frontend at `http://127.0.0.1:8000`
over loopback, with no network hops. C6 to C96 are aggregated (each worker prefills and decodes). At C12, C16, C32 and C1024 the same client run then scores SWE-bench Verified with the
Endpoints SWE-bench service at `d3c57f2`, on the client node.
Baseline network latency: 0.54 ms over loopback (median HTTP time to first byte, measured on a GB300 node of the same cluster).
