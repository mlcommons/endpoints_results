#!/usr/bin/env python3
"""Write one point's system_desc.json: the shared template plus the per-point deployment fields.

Usage: scripts/system_desc_point.py <point_dir> [template]   (template default: templates/system_desc.json)

Shared fields (identical at every point, as §8.2 and the PRISM checker require) come from the template unchanged.
The per-point fields are exactly the ones the checker allows to differ between points
(endpoints-submission-cli submission_checker/checker.py _PER_POINT_SYSTEM_DESC_FIELDS):
tensor_parallel, pipeline_parallel, expert_parallel, data_parallel, batch, config_summary, config_summary_notes.
They are derived from the point's own server_configs/server_config_resolved.yaml (effective values) and router files,
so the description matches what ran (§2.7, §4.5.3, §8.2, §9.2).
"""
import json
import pathlib
import sys

import yaml

point = pathlib.Path(sys.argv[1])
template = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parent.parent / "templates/system_desc.json"
sc = point / "server_configs"
resolved = yaml.safe_load((sc / "server_config_resolved.yaml").read_text())
reps = resolved["replicas"]


def arg(rep, key, default=None):
    v = rep["vllm_args"].get(key, default)
    return v.strip("'") if isinstance(v, str) else v


# every replica must agree on the per-point values, or the point is not one layout
vals = {(arg(r, "tensor-parallel-size", "1"), arg(r, "pipeline-parallel-size", "1"), "enable-expert-parallel" in r["vllm_args"],
         arg(r, "max-num-seqs"), arg(r, "gpu-memory-utilization"), arg(r, "compilation-config")) for r in reps}
if len(vals) != 1:
    sys.exit(f"{point}: replicas differ in their server settings: {vals}")
tp_s, pp_s, ep_on, mns, gmu, cc = vals.pop()
tp, pp, dp = int(tp_s), int(pp_s), len(reps)
ep = tp * pp if ep_on else 1  # vLLM EP spans the TP x PP group; off at every point here
graph = json.loads(cc).get("cudagraph_mode", "default") if cc else "default"
breakable = reps[0]["env"].get("VLLM_USE_BREAKABLE_CUDAGRAPH")
router = "HAProxy (least-connections, sticky on X-Session-ID)" if (sc / "haproxy_router.cfg").exists() else "nginx (split_clients on X-Session-ID)"
def rng(v):
    ids = [int(x) for x in str(v).split(",") if x.strip().isdigit()]
    return f"{ids[0]}-{ids[-1]}" if len(ids) > 1 and ids == list(range(ids[0], ids[-1] + 1)) else str(v)


gpus = ", ".join(rng(r["env"].get("ROCR_VISIBLE_DEVICES", "?")) for r in reps)

d = json.loads(template.read_text())
d.update(
    tensor_parallel=tp,
    pipeline_parallel=pp,
    expert_parallel=ep,
    data_parallel=dp,
    batch=int(mns),
    config_summary=f"TP{tp} PP{pp} EP{ep} DP{dp} ({dp} replicas); DSpark k=5, adaptive verification off",
    config_summary_notes=(
        f"{dp} independent TP{tp} vLLM replicas (GPUs {gpus}) behind the {router} router on :9000; vLLM data-parallel not used; "
        f"no expert parallelism. --max-num-seqs {mns} per replica, --gpu-memory-utilization {gmu}, cudagraph_mode {graph}"
        + (", breakable graphs on (VLLM_USE_BREAKABLE_CUDAGRAPH=1)" if str(breakable) == "1" and graph != "FULL_DECODE_ONLY" else "")
        + f". DP x TP x PP x EP-group = {dp} x {tp} x {pp} = {dp * tp * pp} of 8 GPUs. DSpark k=5, adaptive verification off."
    ),
)
(point / "system_desc.json").write_text(json.dumps(d, indent=2) + "\n")
print(f"{point.name}: TP{tp} PP{pp} EP{ep} DP{dp} batch {mns} gmu {gmu} {graph} router={router.split()[0]}")
