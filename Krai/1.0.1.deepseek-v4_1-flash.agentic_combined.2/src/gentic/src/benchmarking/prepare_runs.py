"""MLPerf runs of one experiment: resolve the configs, claim experiment_N of their signature, write the run
snapshots and the manifest (one param_search_multireplica_mlperf.sh command per run) and experiment.json.

    from benchmarking.prepare_runs import prepare
    exp_dir, commands = prepare(custom="dsv41f")                       # or default=(...), config=(server, bench)
    exp_dir, commands = prepare(custom="dsv41f", dry_run=True)         # nothing written, nothing claimed

`benchmarking mlperf` runs it, then executes the manifest (scripts/execute_runs.sh) or submits it with sbatch.
Signatures and paths come from common.layout (unchanged since the first searches).
"""
import copy
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
from pathlib import Path

import yaml

from common import images, layout
from common.experiment import Run, write_experiment
from common.docker import overlay_from_dir, overlay_mounts, traced_server
from common.engines import ENGINES, parameter_args
from common.layout import slug
from common.platforms import PLATFORMS, cluster, data_dir

from . import agentx

SCRIPT_DIR = Path(__file__).resolve().parent
DOCKER_PROFILER_DIR = "/profiles"  # where the harness mounts a replica's profile folder
EXECUTE_SCRIPT = SCRIPT_DIR / "scripts" / "execute_runs.sh"
SHELL_SCRIPT = SCRIPT_DIR / "scripts" / "param_search_multireplica_mlperf.sh"

DOCKER_DATA_FOLDER = Path("/root/mlperf_bench")
# The MLPerf endpoints client image (CPU only, any GPU vendor)
CONTAINER_IMG = "wongcannan/mlperf-endpoints:v1.1"  # todo: no updates yet, but bump before next submission

MAX_GPUS = 8
# The trace window of a profiled run on a benchmark (a short or long bench, not the profile bench) whose config sets no
# launch.profile_window: a minute of steady state, ten minutes into the benchmark. Tracing a whole 33-minute run on 8
# GPUs makes a report nsys cannot write. The small profile bench (minutes) is traced whole.
DEFAULT_PROFILE_WINDOW = {"start_s": 600, "duration_s": 60}


class ConfigError(ValueError):
    """A server / bench config that cannot run as given; the message names the config and what to change. The CLI
    prints it (no traceback, exit 2); gentic-auto stops on a bad base config and rejects a bad trial with it."""


# The server environment of a run behind the DP router (every vLLM endpoints run): vLLM keeps idle connections longer
# than the router's 4 s (configs/nginx_dp_router.conf), so it never closes one nginx is about to reuse (its default,
# 5 s, gave broken pipes and 502s). Both pins read it (v0.30.0's Python frontend, the nightly's Rust one); a config's
# own value wins.
ROUTED_SERVER_ENV = {"VLLM_HTTP_TIMEOUT_KEEP_ALIVE": 300}

# Server variables that only a file outside the stock images reads: a config that sets them must serve that file
# (an image built from a source that has it, --image-src; a --patch folder with it; or an --image chosen for it), or
# they do nothing and the run measures the stock kernels. GPL_*: the S1 indexer variants of candidate_blocks.py.
SOURCE_VARIABLES = {"GPL_": "candidate_blocks.py"}


def check_source_variables(server_config, image, image_src, overlay):
    """ConfigError when the config sets variables whose file the served image does not have (SOURCE_VARIABLES)."""
    env = (server_config.get("vllm_config") or {}).get("env") or {}
    for prefix, name in SOURCE_VARIABLES.items():
        names = sorted(k for k in env if k.startswith(prefix))
        if names and not (image or image_src or any(os.path.basename(f) == name for f in overlay)):
            raise ConfigError(f"{server_config.get('name')}: {', '.join(names)} select kernels of {name}, which the "
                              f"stock image does not have: serve it with --image-src <a vLLM source that has it> "
                              f"(krai/vllm gentic/s1-indexer) or --patch <a folder with it>")


FIX_WINDOW = ("set launch.profile_window: {{start_s: S, duration_s: D}} with S >= 0, D > 0{cap}, e.g. "
              "{{start_s: 600, duration_s: 60}}; or remove it for the default window")


def profile_window(launch, bench_kind, bench_config):
    """The trace window {start_s, duration_s} of a profiled run, or None to trace the whole benchmark: the config's
    launch.profile_window (checked against the bench), else none on the profile bench, else DEFAULT_PROFILE_WINDOW."""
    window = launch.get("profile_window")
    if not window:
        return None if bench_kind == "profile" else DEFAULT_PROFILE_WINDOW
    cap = ((bench_config.get("settings") or {}).get("timeouts") or {}).get("run_timeout_s")
    what = "the bench's run_timeout_s"
    if agentx.is_agentx(bench_config) and not agentx.problem(bench_config["agentx"]):  # from its measured phase
        cap = agentx.traced_cap(bench_config["agentx"])
        what = (f"the traced run's measured phase: the bench's agentx.duration_s, at most {agentx.MIN_DURATION_S - 1} "
                "s traced (benchmarking/agentx.py)")
    fix = FIX_WINDOW.format(cap=f" and S + D < {cap} ({what})" if cap else "")
    try:
        start, duration = int(window["start_s"]), int(window["duration_s"])
    except (KeyError, TypeError, ValueError):
        raise ConfigError(f"launch.profile_window {window!r} needs integer start_s and duration_s: {fix}") from None
    if start < 0 or duration <= 0:
        raise ConfigError(f"launch.profile_window {window!r} has a negative start or no duration: {fix}")
    if cap and start + duration >= cap:
        raise ConfigError(f"launch.profile_window {window!r} ends at {start + duration} s, after the bench stops at "
                          f"{cap} s: the trace would never be written: {fix}")
    return {"start_s": start, "duration_s": duration}


def value_label(value):
    """Filesystem-safe run_id label; long dict values (e.g. speculative-config) get a compact tag plus a short hash."""
    full = slug(value)
    if not isinstance(value, dict) or len(full) <= 48:
        return full
    tag = [str(value.get("method", "cfg"))]
    if "num_speculative_tokens" in value:
        tag.append(f"k{value['num_speculative_tokens']}")
    if "enable_adaptive_verification" in value:
        tag.append(f"av{int(bool(value['enable_adaptive_verification']))}")
    tag.append(hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()[:6])
    return slug("-".join(tag))

# per-trial spec builder
def build_runs(config, mode, search=True):
    """(run id, the run's var_params values) of a config. search (--hyper-param-search): every combination the mode
    gives (search: the grid; eval: the lists zipped, one point per index); else one run with the first value of each
    list."""
    vllm_config = config["vllm_config"]
    var_params = vllm_config.get("var_params") or []
    if not var_params:
        # Explicit/resolved config: everything is already in fixed_params, one run.
        yield "0001", []
        return
    if not search:
        var_params = [dict(p, values=p["values"][:1]) for p in var_params]

    # * For search mode, grid (cartesian product) iterator across range arrays defined in yaml
    # * For eval mode, each index across all arrays represent one full trial
    if mode == "search":
        param_iterator = enumerate(
            itertools.product(*(parameter["values"] for parameter in var_params)), 
            start=1,
        )
    elif mode == "eval":
        if not all(len(parameter["values"]) == len(var_params[0]["values"]) for parameter in var_params):
            raise ValueError("All var_params must have the same length for eval mode. Refer to prepare_runs.py/build_runs for more info.")
        param_iterator = enumerate(
            zip(*(parameter["values"] for parameter in var_params)),
            start=1,
        )
    else:
        raise ValueError(f"mode {mode!r}: search or eval")

    for index, values in param_iterator:
        selected_params = [
            {
                "name": parameter["name"],
                "value": value,
                "append_to": parameter.get("append_to"),
            }
            for parameter, value in zip(var_params, values)
        ]
        labels = [
            f"{slug(parameter.get('label', parameter['name']))}-{value_label(value)}"
            for parameter, value in zip(var_params, values)
        ]
        run_id = f"{index:04d}__{'__'.join(labels)}"
        if len(run_id) > 200:  # stay well under the 255-byte path-component limit
            run_id = f"{run_id[:180]}__{hashlib.sha1(run_id.encode()).hexdigest()[:10]}"
        yield run_id, selected_params

def patch_hash(overlay):
    """Six hex digits of a patch's files (names and contents): patched experiments get their own signature."""
    h = hashlib.sha1()
    for rel, host in sorted(overlay.items()):
        h.update(rel.encode())
        with open(host, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:6]


def apply_params(vllm_config, selected_params, max_gpus=MAX_GPUS, engine=None):
    """Apply one run's var_params to vllm_config (in place: fixed_params gets the values, var_params goes), with the
    start-up guards; returns (num_replicas, gpus_per_server). Shared by the MLPerf harness and the quick benchmark.
    The flags are in `engine`'s names (common.engines; default vLLM)."""
    for parameter in selected_params:
        target = vllm_config["fixed_params"]
        if parameter.get("append_to"):
            target = target[parameter["append_to"]]
        target[parameter["name"]] = parameter["value"]
    vllm_config.pop("var_params", None)

    fixed_params = vllm_config["fixed_params"]
    max_tokens = fixed_params.get("max-num-batched-tokens")
    compilation_config = fixed_params.get("compilation-config")

    # * Runtime checks/caps on some params to prevent startup issues

    # * 1. Ensuring num-replicas * TP * DP = the GPUs (MAX_GPUS for the harness)
    gpus_per_server = (engine or ENGINES["vllm"]).gpus(fixed_params)
    if gpus_per_server < 1 or gpus_per_server > max_gpus or max_gpus % gpus_per_server != 0:
        raise ValueError(
            f"Invalid GPUs per server (tensor-parallel-size * data-parallel-size): {gpus_per_server}. "
            f"Must divide MAX_GPUS={max_gpus}."
        )
    num_replicas = max_gpus // gpus_per_server

    # * 2. Capping cudagraph max sizes to max-tokens we are currently testing
    if max_tokens is not None and isinstance(compilation_config, dict):
        max_capture = compilation_config.get("max_cudagraph_capture_size")

        if max_capture is not None and max_tokens < max_capture:
            compilation_config["max_cudagraph_capture_size"] = max_tokens

            capture_sizes = compilation_config.get("cudagraph_capture_sizes")
            if capture_sizes is not None:
                compilation_config["cudagraph_capture_sizes"] = [
                    size for size in capture_sizes if size <= max_tokens
                ]
    return num_replicas, gpus_per_server


def write_lines(path, items):
    path.write_text("".join(f"{x}\n" for x in items))


def write_harness_platform(run_dir, plat, image, engine, profile, vllm_args):
    """The platform's part of the harness script's docker commands, read from the run's folder (one definition, in
    common/, for both the script and `benchmarking quick`):
    - gpu_args.txt: `docker run` arguments that give a server its GPUs ({GPUS}: the replica's);
    - trace_*.txt (a profiled run): the command that wraps the server (common.docker traced_server: nsys from the
      cluster's install, mounted at /opt/nsys; rocprofv3 from the image), its environment, `docker run -v` specs, and
      extra serve flags (vLLM's profiler, unless the config sets one). The trace goes to the replica's profile folder,
      mounted at DOCKER_PROFILER_DIR (nsys: trace.nsys-rep; rocprofv3: rocpd/), where profiling finds it.
    An unprofiled run gets gpu_args.txt only. A platform without a trace tool raises NotImplementedError, and a
    cluster without the tool's install FileNotFoundError (both before the run starts)."""
    write_lines(run_dir / "gpu_args.txt", plat.docker_gpu_args("{GPUS}"))
    if not profile:
        return
    # the harness starts the server on the GPU node, which may not be this one (a --slurm run prepared on the login
    # node): an install found only there is resolved there
    prefix, env, mounts, flags = traced_server(image, DOCKER_PROFILER_DIR, engine, plat, elsewhere=True)
    if "--profiler-config" in vllm_args and "--profiler-config" in flags:
        i = flags.index("--profiler-config")
        flags = flags[:i] + flags[i + 2:]
    write_lines(run_dir / "trace_cmd.txt", prefix)
    write_lines(run_dir / "trace_env.txt", (f"{k}={v}" for k, v in env.items()))
    write_lines(run_dir / "trace_mounts.txt", mounts)
    write_lines(run_dir / "trace_serve_args.txt", flags)


def resolved_configs(server_config, bench_config, selected_params, patched_yaml_name, run_docker_mnt_bench_results_dir,
                     engine=None):
    """The run's server and bench configs. engine: the engine that serves the run (common.engines; default the
    config's launch.engine); a vLLM config on another engine gets its flags translated and launch.engine set."""
    server_config_resolved = copy.deepcopy(server_config)
    bench_config_resolved = copy.deepcopy(bench_config)
    vllm_config = server_config_resolved["vllm_config"]
    flag_engine = ENGINES[server_config["launch"].get("engine", "vllm")]
    run_engine = ENGINES[engine or flag_engine.name]
    if run_engine is not flag_engine and flag_engine.name != "vllm":
        raise ValueError(f"a {flag_engine.name} config runs on {flag_engine.name} only (its flags are not vLLM's)")
    num_replicas, gpus_per_server = apply_params(vllm_config, selected_params, engine=flag_engine)
    if run_engine is not flag_engine:
        vllm_config["fixed_params"] = run_engine.translate(vllm_config["fixed_params"])
        server_config_resolved["launch"]["engine"] = run_engine.name
    fixed_params = vllm_config["fixed_params"]
    target_concurrency = server_config_resolved["launch"].get("target_concurrency")
    if agentx.is_agentx(bench_config):  # the client's settings are its command line (agentx.command)
        bench_config_resolved["name"] = patched_yaml_name
        if target_concurrency is not None:
            bench_config_resolved["agentx"]["concurrency"] = target_concurrency
        # one server, as AgentX measures (its throughput per GPU): a TP4 server runs alone, not one per 4 GPUs
        return server_config_resolved, bench_config_resolved, 1, gpus_per_server
    model_params = bench_config_resolved.get("model_params") or {}
    if model_params.get("top_k") == 0 and run_engine.top_k_off != 0:  # top-k off, as this engine says it
        model_params["top_k"] = run_engine.top_k_off

    # * 3. Patch model, endpoint ports to create per-run container yaml
    # (this is done in case TP becomes a grid param in the future)
    bench_config_resolved["model_params"]["name"] = server_config_resolved["launch"]["model"]
    bench_config_resolved["endpoint_config"]["endpoints"] = [
        f"http://localhost:{8000 + replica_index}"
        for replica_index in range(num_replicas)
    ]

    # * 4. Patch yaml name + report_dir for consistent performance report dumping from benchmarking container
    bench_config_resolved["name"] = patched_yaml_name
    bench_config_resolved["report_dir"] = str(run_docker_mnt_bench_results_dir.resolve())

    # * 5. If fixed_params include target qps (which should come from var_params during server search/eval), patch container to enable higher serving load
    target_qps = fixed_params.pop("target_qps", None)
    if target_qps is not None:
        bench_config_resolved["settings"]["load_pattern"]["target_qps"] = target_qps

    # * 6. If fixed_params include target concurrency (for endpoints), patch container to enable different throughput regions
    if target_concurrency is not None:
        bench_config_resolved["settings"]["load_pattern"]["target_concurrency"] = target_concurrency

    return server_config_resolved, bench_config_resolved, num_replicas, gpus_per_server

def agentx_client(server_config, bench_config, dry_run, log):
    """An AgentX bench's client: (its environment, the tokenizer's folder), or None for another bench. Checks the
    configs first (a ConfigError before anything is written: an agentx server config, which gives the concurrency),
    then sets the client up on the login node (compute nodes need no network)."""
    cfg = bench_config.get("agentx")
    if not cfg:
        return None
    launch = server_config["launch"]
    if agentx.problem(cfg):
        raise ConfigError(agentx.problem(cfg))
    if launch.get("scenario") != "agentx" or not launch.get("target_concurrency"):
        raise ConfigError(f"an AgentX bench config needs a server config with launch.scenario: agentx and "
                          f"launch.target_concurrency (the concurrent agent clients); it has scenario "
                          f"{launch.get('scenario')!r}, target_concurrency {launch.get('target_concurrency')!r}")
    if dry_run:
        return agentx.client_dir(cfg["harness"]), launch["model"]
    venv = agentx.ensure_client(cfg["harness"], log)
    return venv, agentx.ensure_inputs(venv, cfg["hf_dataset"], launch["model"],
                                      server_config["vllm_config"]["fixed_params"].get("revision"), log)


def swap_docker_dir(org_dir, platform):
    return DOCKER_DATA_FOLDER / Path(org_dir).relative_to(data_dir(platform))


def prepare(custom=None, default=None, config=None, dry_run=False, log=print, image=None, profile=False, patch=None,
            hyper_param_search=False, engine=None, pin=None, image_src=None):
    """Prepare an MLPerf experiment; returns (its engines folder, [(run_id, command)]). image / image_src / pin: the
    serving image as common.images.resolve picks it (--image, --image-src, --pin, the config's pin, the environment's).
    engine: --engine (common.engines; default the config's launch.engine, else vllm); another engine than vLLM writes
    serve_cmd.txt next to each run, read by the harness script. profile: record a trace (launch.profile; its window:
    profile_window). patch: a kernel patch folder (`kernels patch`) served over the engine's installed package; the
    signature gets patch_k<hash of its files>. hyper_param_search: every combination of the config's var_params (its
    mode: a search grid, or eval points zipped); else one run with the first value of each."""
    m = layout.load_mlperf(custom, default, config, engine)
    server_config, bench_config, platform, mode = m["server_config"], m["bench_config"], m["platform"], m["mode"]
    launch = server_config["launch"]
    run_engine = ENGINES[m["engine"]]
    # the config's pin is one of its own engine's builds
    launch_pin = launch.get("vllm_pin") if m["engine"] == launch.get("engine", "vllm") else None
    if profile:
        launch["profile"] = True
    # checked before anything is written: a window that cannot fit the bench stops here
    window = profile_window(launch, m["bench_kind"], bench_config) if launch["profile"] else None
    overlay = {}
    if patch:
        overlay = overlay_from_dir(patch, run_engine.name)
        if not overlay:
            raise ConfigError(f"--patch {patch}: no {run_engine.name} files in it (pass the folder `kernels patch` "
                              "writes)")
        launch["patch_num"] = "k" + patch_hash(overlay)
    check_source_variables(server_config, image, image_src, overlay)  # before an image is built for nothing
    image = images.resolve(image, image_src, pin, log, PLATFORMS[platform], run_engine.name, pinned=launch_pin)
    runs = list(build_runs(server_config, mode, search=hyper_param_search))
    client = agentx_client(server_config, bench_config, dry_run, log)
    patch_num = layout.mlperf_patch(launch)
    signature_prefix = layout.mlperf_signature(**m)
    lay = layout.claim("mlperf", signature_prefix, platform) if not dry_run else \
        layout.Layout("mlperf", signature_prefix, "experiment_test_dry_run", platform)
    signature = f"{signature_prefix}/{lay.experiment}"
    data = Path(data_dir(platform)).resolve()

    # engines: the in-repository snapshot of the experiment (configs, scripts, manifest, small results)
    kernel_results_dir = Path(lay.engines)
    # results: per-run docker mounts, logs, caches, outputs (large volume storage)
    bench_results_dir = Path(lay.results) / "results_multireplica"
    profiles_dir = Path(lay.profiles)

    log(f"Sweep: {signature}")
    log(f"Combinations: {len(runs)}")
    if not dry_run:
        for d in (kernel_results_dir / "logs", kernel_results_dir / "configs", bench_results_dir):
            d.mkdir(parents=True, exist_ok=True)
        if launch["profile"]:
            profiles_dir.mkdir(parents=True, exist_ok=True)
        # Snapshot the search / eval config, the bench config and the scripts (consistent sbatch execution)
        (kernel_results_dir / "configs/server_config.yaml").write_text(yaml.safe_dump(server_config, sort_keys=False))
        (kernel_results_dir / "configs/bench_config.yaml").write_text(yaml.safe_dump(bench_config, sort_keys=False))
        shutil.copy(SHELL_SCRIPT, kernel_results_dir / "param_search_multireplica_mlperf.sh")
        shutil.copy(EXECUTE_SCRIPT, kernel_results_dir / "execute_runs.sh")
        log(f"Snapshot of the {mode} configs and scripts in {kernel_results_dir}")

    commands, run_records = [], []
    here = cluster()
    mounts = here.mounts if here.platform == platform else []  # shared folders exist on this cluster only
    for run_id, selected_params in runs:
        run_results_dir = bench_results_dir / run_id
        run_profiles_dir = profiles_dir / run_id
        patched_yaml_name = f"multireplica-{signature}-{run_id}"
        server_config_resolved, bench_config_resolved, num_replicas, gpus_per_server = resolved_configs(
            server_config, bench_config, selected_params, patched_yaml_name,
            swap_docker_dir(run_results_dir, platform), run_engine.name)
        vllm_args = parameter_args(server_config_resolved["vllm_config"]["fixed_params"])
        if not dry_run:
            run_results_dir.mkdir(parents=True, exist_ok=True)
            (run_results_dir / "server_config_resolved.yaml").write_text(
                yaml.safe_dump(server_config_resolved, sort_keys=False))
            (run_results_dir / "bench_config_resolved.yaml").write_text(
                yaml.safe_dump(bench_config_resolved, sort_keys=False))
            if launch["profile"]:
                for i in range(num_replicas):
                    (run_profiles_dir / f"replica-{i}").mkdir(parents=True, exist_ok=True)
                if window:  # read by the harness script: start and stop the trace on a timer
                    (run_results_dir / "profile_window.env").write_text(
                        f"PROFILE_START_S={int(window['start_s'])}\nPROFILE_DURATION_S={int(window['duration_s'])}\n"
                        + (f"PROFILE_AFTER={shlex.quote(agentx.MEASURED)}\n" if client else ""))
            if run_engine.name != "vllm":  # read by the harness script: the serve command before --host / --port
                (run_results_dir / "serve_cmd.txt").write_text(
                    "".join(a + "\n" for a in run_engine.serve_args(launch["model"])))
                if launch["profile"] and run_engine.profile_start:  # and the body of POST /start_profile
                    (run_results_dir / "profile_start.json").write_text(json.dumps(run_engine.profile_start))
            if mounts:  # read by the harness script: the cluster's shared folders (model weights), read-only
                (run_results_dir / "cluster_mounts.txt").write_text("".join(f"{m}:{m}:ro\n" for m in mounts))
            if client:  # read by the harness script: the AgentX client instead of the MLPerf one
                venv, tokenizer = client
                argv = agentx.command(bench_config_resolved["agentx"], venv, ["http://localhost:8000"],
                                      launch["model"], tokenizer, bench_config_resolved["agentx"]["concurrency"],
                                      str(run_results_dir / "agentx"), window)
                (run_results_dir / "client_cmd.txt").write_text("".join(a + "\n" for a in argv))
                (run_results_dir / "client_env.txt").write_text(
                    "".join(f"{k}={v}\n" for k, v in agentx.client_env().items()))
            if overlay:  # read by the harness script: one docker -v per patched file
                (run_results_dir / "overlay_mounts.txt").write_text(
                    "".join(spec + "\n" for spec in overlay_mounts(overlay, PLATFORMS[platform])))

        env = server_config_resolved["vllm_config"].get("env") or {}
        if launch["scenario"] == "endpoints" and run_engine.name == "vllm":  # served behind the DP router
            env = {**ROUTED_SERVER_ENV, **env}
        env_args = []
        for name, value in env.items():
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
                raise ValueError(f"Invalid environment variable name: {name!r}")
            env_args.append(f"{name}={value}")
        bench_mode = launch.get("bench_mode", "perf") if launch["scenario"] == "endpoints" else ""
        if not dry_run:
            write_harness_platform(run_results_dir, PLATFORMS[platform], image, run_engine.name,
                                   profile=launch["profile"], vllm_args=vllm_args)
        command = [
            "bash",
            str((kernel_results_dir / "param_search_multireplica_mlperf.sh").resolve()),
            # launch configs
            launch["bench_size"], launch["scenario"], platform, bench_mode, patch_num, signature, launch["model"],
            # flags
            str(num_replicas), str(gpus_per_server), str(launch["profile"]).lower(), str(launch["no_flag"]).lower(),
            image, CONTAINER_IMG,
            # directories
            str(data), str(kernel_results_dir.resolve()), str(run_results_dir.resolve()),
            str(run_profiles_dir.resolve()), str(swap_docker_dir(run_results_dir, platform).resolve()),
            str(swap_docker_dir(run_profiles_dir, platform).resolve()),
            # vllm env + args
            str(len(env_args)), *env_args, *vllm_args,
        ]
        commands.append((run_id, command))
        concurrency = layout.mlperf_concurrency(server_config, bench_config)
        run_records.append(Run(run_id=run_id, model=launch["model"], vllm_args=vllm_args, envs=env_args,
                               profile=bool(launch["profile"]), bench_results=str(run_results_dir),
                               profiles_dir=str(run_profiles_dir), vllm_image=image, data_folder=str(data),
                               server_gpus=gpus_per_server, patch=os.path.abspath(patch) if patch else None if patch_num == "no_patch" else patch_num,
                               bench={"scenario": launch["scenario"], "concurrency": concurrency},
                               engine=run_engine.name))
    if not dry_run:
        with (kernel_results_dir / "manifest.txt").open("w", encoding="utf-8") as f:
            for run_id, command in commands:
                f.write(f"{run_id}\t{shlex.join(command)}\n")
        # selection: how to prepare the same runs again (gentic-auto's A/B runs)
        selection = {"custom": custom} if custom else {"default": list(default)} if default else \
            {"config": [os.path.abspath(c) for c in config]}
        selection["hyper_param_search"] = hyper_param_search
        if run_engine.name != "vllm":
            selection["engine"] = run_engine.name
        write_experiment(str(kernel_results_dir), run_records, kind="mlperf", signature=signature_prefix,
                         platform=platform, mode=mode, scenario=launch["scenario"], data_path=lay.big,
                         selection=selection)
    return str(kernel_results_dir), commands
