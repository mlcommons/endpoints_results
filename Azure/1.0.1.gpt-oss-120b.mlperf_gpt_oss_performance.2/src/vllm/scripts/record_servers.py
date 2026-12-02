"""Record how every vLLM server of a run was launched, for the run folder's
server_configs/servers.json (MLPerf Endpoints rules §8.1, point-specific server configs).

Called by run_benchmark.sh once all servers answer. It reads `docker inspect` of each
server container (over ssh for a remote host), so the file holds what actually ran: the
vLLM arguments, the environment set on top of the image, the GPUs, the CPU binding and
the mounts. It also records run_benchmark.sh's options and this repository's commit.
scripts/write_disclosures.py reads it to describe the point's parallelism (§8.2).

Usage: record_servers.py <out.json> <image> [KEY=VALUE ...] -- <[host:]container> ...
"""

import datetime
import json
import os
import subprocess
import sys


def docker_inspect(spec: str) -> tuple[str, dict]:
    host, _, name = spec.rpartition(":")
    cmd = ["docker", "inspect", name]
    if host:
        cmd = ["ssh", "-o", "BatchMode=yes", host, *cmd]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return host, json.loads(out)[0]


def main() -> None:
    out, image, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    sep = rest.index("--")
    options = dict(kv.split("=", 1) for kv in rest[:sep])
    image_info = json.loads(subprocess.run(["docker", "image", "inspect", image], check=True,
                                           capture_output=True, text=True).stdout)[0]
    image_env = set(image_info["Config"].get("Env") or [])
    servers = []
    for spec in rest[sep + 1:]:
        host, c = docker_inspect(spec)
        env = [e for e in c["Config"].get("Env") or [] if e not in image_env]
        hc = c["HostConfig"]
        servers.append({
            "container": c["Name"].lstrip("/"),
            "host": host or None,
            "image": c["Config"]["Image"],
            "image_id": c["Image"],
            "args": c["Args"],                       # the vLLM entrypoint's arguments: ["serve", "--model", ...]
            # Variables set on top of the image's own environment. One the launch script passes with
            # the same value the image already has (e.g. HIP_FORCE_DEV_KERNARG=1) is not listed.
            "env": env,
            "gpus": next((e.split("=", 1)[1] for e in env if e.startswith("HIP_VISIBLE_DEVICES=")), None),
            "cpuset_cpus": hc.get("CpusetCpus") or None,
            "cpuset_mems": hc.get("CpusetMems") or None,
            # Host paths are reduced to their last component: what was mounted, not where it lives.
            "mounts": [f"{os.path.basename(m['Source'].rstrip('/'))} -> {m['Destination']}"
                       for m in c.get("Mounts", [])],
        })
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    git = lambda *a: subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True).stdout.strip()
    doc = {
        "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "image": image,
        "image_digests": image_info.get("RepoDigests") or [],
        "options": options,                          # run_benchmark.sh options of this run
        "setups_commit": git("rev-parse", "HEAD") or None,
        "setups_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "servers": servers,
    }
    with open(out, "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
