#!/usr/bin/env python3
"""Write one point's system_desc.json: the shared template plus the per-point deployment fields.

Usage: scripts/system_desc_point_stock.py <point_dir> <template>

Shared fields come from the template unchanged (they must be identical at every point). The
per-point fields are the ones the PRISM checker allows to differ between points
(tensor_parallel, pipeline_parallel, expert_parallel, data_parallel, batch, config_summary,
config_summary_notes); they are derived from the point's own server_configs/server_config_resolved.yaml.
"""
import json
import pathlib
import sys

import yaml

point = pathlib.Path(sys.argv[1])
template = pathlib.Path(sys.argv[2])
sc = point / "server_configs"
reps = yaml.safe_load((sc / "server_config_resolved.yaml").read_text())["replicas"]


def arg(rep, key, default=None):
    v = rep["vllm_args"].get(key, default)
    return v.strip("'") if isinstance(v, str) else v


vals = {(arg(r, "tensor-parallel-size", "1"), arg(r, "pipeline-parallel-size", "1"), "enable-expert-parallel" in r["vllm_args"],
         arg(r, "max-num-seqs"), arg(r, "gpu-memory-utilization"), arg(r, "compilation-config")) for r in reps}
if len(vals) != 1:
    sys.exit(f"{point}: replicas differ in their server settings: {vals}")
tp_s, pp_s, ep_on, mns, gmu, cc = vals.pop()
tp, pp, dp = int(tp_s), int(pp_s), len(reps)
ep = tp * pp if ep_on else 1
graph = json.loads(cc).get("cudagraph_mode", "default") if cc else "default"
gpus = ", ".join(str(r.get("gpus", "?")) for r in reps)
d = json.loads(template.read_text())
d.update(
    tensor_parallel=tp,
    pipeline_parallel=pp,
    expert_parallel=ep,
    data_parallel=dp,
    batch=int(mns),
    config_summary=f"TP{tp} PP{pp} EP{ep} DP{dp} ({dp} replicas); DSpark k=5, adaptive verification off",
    config_summary_notes=(
        f"{dp} independent TP{tp} vLLM replicas (GPUs {gpus}) behind the nginx session router on :8000; vLLM data-parallel not used; "
        f"no expert parallelism. --max-num-seqs {mns} per replica, --gpu-memory-utilization {gmu}, cudagraph_mode {graph}. "
        f"DP x TP x PP x EP-group = {dp} x {tp} x {pp} = {dp * tp * pp} of 8 GPUs. DSpark k=5, adaptive verification off."
    ),
)
(point / "system_desc.json").write_text(json.dumps(d, indent=2) + "\n")
print(f"{point.name}: TP{tp} PP{pp} EP{ep} DP{dp} batch {mns} gmu {gmu} {graph}")
