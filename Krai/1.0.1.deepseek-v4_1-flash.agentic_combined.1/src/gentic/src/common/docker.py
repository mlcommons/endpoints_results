"""`docker run` in the serving image, as the calling user, so nothing written to shared storage is owned by root.

    args = docker.run_args(gpus="4", mounts=[exp_dir], tools=["nsys"], overlay=overlay_files)

- GPU work sees the GPUs in `gpus` (renumbered from 0 inside the container); the flags come from the platform.
- Paths are mounted at the same absolute location, so file names stay valid on both sides.
- `tools` mounts the host's profiler installs (from the cluster config) read-only, unless the image has the tool
  (rocprofv3 in the ROCm images); their executables inside the container are TOOL_EXE. The cluster's `mounts`
  (shared model weights) are mounted read-only too, and the platform's library caches writable (`writable_caches`).
- `overlay` mounts edited vLLM files over the installed package: {path under the vLLM package ("vllm/..."): host
  file}. That is how kernel edits and patches run without rebuilding the image.
- `as_root=True` (only `kernels build`: the image lacks git and cmake, which it installs) must write to Lustre only.
"""
from __future__ import annotations

import json
import os
import subprocess

from .platforms import TOOL_BIN, cache_dir, cluster, data_dir, platform

# a profiler inside the container: the mounted install, or the image's own on its PATH
TOOL_EXE = {t: f"/opt/{t}/{rel}" if rel else t for t, rel in TOOL_BIN.items()}


def hf_cache():
    return os.path.join(data_dir(), "hf_cache")


def user_env():
    """Environment for running as a user the image does not know (no home, no passwd entry), offline."""
    user = os.environ.get("USER") or str(os.getuid())
    return {"HOME": "/tmp/home", "USER": user, "LOGNAME": user, "XDG_CACHE_HOME": "/tmp/home/.cache",
            "HF_HOME": hf_cache(), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def user_args():
    """`docker run` flags that run a container as the calling user: its uid and primary group, plus the group of the
    shared data folder when the user is in it (HPE: third-party). Without that group a container cannot write where
    the team can, e.g. into the brain's compile cache another member created; `docker --user` drops the
    supplementary groups. A data folder that does not exist (yet) adds no group."""
    args = ["--user", f"{os.getuid()}:{os.getgid()}"]
    try:
        shared = os.stat(data_dir()).st_gid
    except FileNotFoundError:
        return args
    if shared != os.getgid() and shared in os.getgroups():
        args += ["--group-add", str(shared)]
    return args


def tool_mounts(tools, elsewhere=False):
    """`docker run -v` specs of the host's installs of `tools` (the cluster's tool_dir) at /opt/<tool>, read-only;
    none for a tool the image has (rocprofv3). FileNotFoundError when the cluster has no install. elsewhere: the
    container starts on another node (a --slurm run prepared on the login node, which may have no install): without
    one here, the cluster's glob, resolved on that node (the harness takes its newest match, as tool_dir does)."""
    out = []
    for t in (t for t in tools if TOOL_BIN.get(t)):
        try:
            out.append(f"{cluster().tool_dir(t)}:/opt/{t}:ro")
        except FileNotFoundError:
            if not (elsewhere and cluster().tools.get(t)):
                raise
            out.append(f"{cluster().tools[t]}:/opt/{t}:ro")
    return out


def run_args(image=None, gpus=None, mounts=(), env=None, name=None, detach=False, tools=(), overlay=None,
             workdir=None, entrypoint=None, as_root=False, readonly=(), labels=None, volumes=()):
    """The `docker run ... IMAGE` prefix; append the command (with `entrypoint`, its arguments). gpus: "4", "4,5",
    None (all) or "none" (no GPU). volumes: `-v` specs as they are (traced_server's mounts)."""
    plat = platform()
    cmd = ["docker", "run", "--detach" if detach else "--rm", "--ipc=host", "--network=host", "--shm-size=16g"]
    if not as_root:
        cmd += user_args()
    if name:
        cmd += ["--name", name]
    for k, v in (labels or {}).items():
        cmd += ["--label", f"{k}={v}"]
    if gpus != "none":
        cmd += plat.docker_gpu_args(gpus)
    if "ncu" in tools:
        cmd += ["--cap-add=SYS_ADMIN"]
    for path in sorted({os.path.abspath(m) for m in mounts if m}):
        cmd += ["-v", f"{path}:{path}"]
    for path in sorted({os.path.abspath(m) for m in readonly if m}):
        cmd += ["-v", f"{path}:{path}:ro"]
    if os.path.isdir(hf_cache()):
        cmd += ["-v", f"{hf_cache()}:{hf_cache()}:ro"]
    for path in cluster().mounts:
        cmd += ["-v", f"{path}:{path}:ro"]
    for spec in [*tool_mounts(tools), *volumes, *overlay_mounts(overlay, plat)]:
        cmd += ["-v", spec]
    if not as_root and gpus != "none":
        caches = writable_caches(image or plat.serving_image, plat)
        for path in caches.values():
            cmd += ["-v", f"{path}:{path}"]
        env = dict(plat.container_env, **caches, **(env or {}))
    for k, v in dict({} if as_root else user_env(), **(env or {})).items():
        cmd += ["-e", f"{k}={v}"]
    if workdir:
        cmd += ["-w", workdir]
    if entrypoint:
        cmd += ["--entrypoint", entrypoint]
    return cmd + [image or plat.serving_image]


def writable_caches(image, plat=None):
    """{environment variable: host folder} for the platform's library caches inside the image's read-only
    site-packages (AMD: AITER's FlyDSL kernels): a copy of each on the data storage, one per image, seeded from the
    image once, which the library then writes to as it compiles. A user container fails there otherwise. An image
    without the folder seeds an empty copy; a failed copy (docker or cp) raises RuntimeError and leaves nothing, so
    the next call seeds again."""
    import re
    import shutil
    plat = plat or platform()
    out = {}
    for var, rel in plat.writable_caches.items():
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{rel}@{image}")
        path = os.path.join(cache_dir(), name)
        if not os.path.isdir(path):
            tmp = path + f".tmp{os.getpid()}"
            os.makedirs(tmp, exist_ok=True)
            src = os.path.join(plat.site_packages, rel)
            try:
                subprocess.run(["docker", "run", "--rm", *user_args(), "-v",
                                f"{tmp}:{tmp}", "--entrypoint", "bash", image, "-c",
                                f"if [ -d {src} ]; then cp -r {src}/. {tmp}/; fi"],
                               capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError as e:
                shutil.rmtree(tmp, ignore_errors=True)
                raise RuntimeError(f"seeding the writable cache {path} from {src} in {image} failed "
                                   f"(exit {e.returncode}): {(e.stderr or '').strip()[-500:]}") from None
            try:
                os.rename(tmp, path)
            except OSError:  # another process seeded it first
                subprocess.run(["rm", "-rf", tmp])
        out[var] = path
    return out


def traced_server(image, folder, engine="vllm", plat=None, elsewhere=False):
    """How a server runs under the platform's trace tool, its trace written into `folder` (as the container sees
    it): (command prefix, environment, `docker run -v` specs, extra serve flags). One definition for `benchmarking
    quick` and the MLPerf harness (prepare_runs writes it into the run's folder as trace_*.txt for the script). The
    mounts: the host's install of a tool the image lacks (nsys: the cluster's tool_dir at /opt/nsys, TOOL_EXE) and
    trace_site, read-only. FileNotFoundError when the cluster has no install of the tool. elsewhere: the server starts
    on another node than this (tool_mounts)."""
    from .images import image_env
    plat = plat or platform()
    tool = plat.require("trace_tool")
    prefix = [TOOL_EXE[tool], *plat.trace_args, *plat.trace_output(folder)]
    env, mounts = plat.trace_env(folder), tool_mounts([tool], elsewhere)
    if plat.trace_site:  # its sitecustomize opens the trace window; the image's own PYTHONPATH stays behind it
        mounts.append(f"{plat.trace_site}:{plat.trace_site}:ro")
        base = image_env(image, "PYTHONPATH")
        env["PYTHONPATH"] = plat.trace_site + (":" + base if base else "")
    serve = []
    if engine == "vllm":
        if plat.vllm_profiler:  # /start_profile and /stop_profile open and close the trace window
            serve = ["--profiler-config", json.dumps({"profiler": plat.vllm_profiler}, separators=(",", ":"))]
        serve += plat.trace_serve_args
    return prefix, env, mounts, serve


def remove_labeled(labels, timeout=300):
    """Stop and remove every container with all these labels (e.g. this user's leftovers of an interrupted run)."""
    cmd = ["docker", "ps", "-aq"] + [a for k, v in labels.items() for a in ("--filter", f"label={k}={v}")]
    out = subprocess.run(cmd, capture_output=True, text=True)
    for cid in out.stdout.split() if out.returncode == 0 else []:
        stop(cid, timeout=timeout)


def running(name):
    out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True)
    return out.stdout.strip() == "true"


def stop(name, timeout=300, wait=120):
    """Stop (SIGTERM, so a profiler writes its report) and remove a detached container; returns once its name is free
    (`docker rm -f` returns while a --rm container is still being removed, and a new one of that name would fail)."""
    import time
    subprocess.run(["docker", "stop", "-t", str(timeout), name], capture_output=True)
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    for _ in range(wait):
        if subprocess.run(["docker", "container", "inspect", name], capture_output=True).returncode != 0:
            return
        time.sleep(1)


def overlay_mounts(overlay, plat=None):
    """`docker -v` specs that mount each overlaid file read-only over the image's installed vLLM (an absolute key:
    at that path, another engine's)."""
    site = (plat or platform()).site_packages
    return [f"{os.path.abspath(host)}:{os.path.join(site, rel)}:ro" for rel, host in sorted((overlay or {}).items())]


def overlay_from_dir(folder, engine="vllm"):
    """{rel: host file} for every file under folder/vllm/ (the layout `kernels patch` writes); another engine's
    files (folder/python/sglang/...) are keyed by their absolute place in its image. Files under
    folder/site-packages/ (an expert's edit of a kernel library, e.g. site-packages/aiter/ops/...) go over the image's
    installed packages."""
    from .engines import ENGINES
    eng, out = ENGINES[engine], {}
    libs = os.path.join(folder, "site-packages")
    for dirpath, _, files in os.walk(libs):
        for f in files:
            if not f.endswith(".pyc"):
                host = os.path.join(dirpath, f)
                out[os.path.join(platform().site_packages, os.path.relpath(host, libs))] = host
    root = os.path.join(folder, eng.py_dir.split("/")[0])
    for dirpath, _, files in os.walk(root):
        for f in files:
            if not f.endswith(".pyc"):
                host = os.path.join(dirpath, f)
                rel = os.path.relpath(host, folder)
                out[eng.installed(rel) if eng.install_root else rel] = host
    return out
