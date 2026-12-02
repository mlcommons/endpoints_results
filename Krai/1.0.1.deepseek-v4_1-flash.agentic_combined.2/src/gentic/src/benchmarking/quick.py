"""quick: a short benchmark of a small model, minutes end to end, to test the whole loop (benchmark -> profile ->
kernels -> patch -> benchmark). Run it on a GPU node with Docker:

    uv run benchmarking quick --preset qwen3.6-35b-a3b --profile          a new experiment of that signature
    uv run benchmarking quick --preset qwen3.6-35b-a3b --run-set max-num-seqs=32 --run-id hp-32 --add
                                                                          one more run (a hyper-parameter trial)
    uv run benchmarking quick --preset qwen3.6-35b-a3b --hyper-param-search   one run per point of the preset's grid
    uv run benchmarking quick --preset qwen3.6-35b-a3b --patch            serve the experiment's kernel patch

The experiment flags (--preset, --set, --env, --concurrency, ...: common.layout) give the signature, so later commands
find it with the same flags. --run-set changes one run only. The server is `vllm serve` in the serving image as the
calling user; the client is `vllm bench serve` on random prompts in the same container. With --profile, the
platform's trace tool (common.platforms: nsys on NVIDIA, mounted from the host; rocprofv3 on AMD, in the image)
records only the benchmark: the engine's profiler starts and stops on /start_profile and /stop_profile, and on NVIDIA
every engine step is an NVTX range (the exact prefill / decode split).

--engine sglang serves with SGLang (`sglang serve` in its pin's image) instead: a preset's vLLM flags are
translated (common.engines), or a preset with launch.engine: sglang has SGLang's own. The client is the same
`vllm bench serve`, in a container of the vLLM image, so both engines are measured alike.

Writes (common.layout: engines/ for summaries, the results folder on the data storage for traces):

  experiment.json                     the runs and the experiment's configuration, read by every library
  runs/<run_id>/bench.json            `vllm bench serve` results
  runs/<run_id>/server.log            server output; bench.log the client's
  runs/<run_id>/timeline.txt          SERVER_READY / START_PROFILE / BENCH_START / BENCH_END / STOP_PROFILE
  runs/<run_id>/probe.json            greedy answers to PROBE_PROMPTS: a patched run must give the base run's
  <results>/profiles/<run_id>/replica-0/   --profile: trace.nsys-rep and its trace.sqlite export (nsys), or rocpd/ (rocprofv3)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

from common import docker, engines, images, layout
from common.experiment import Experiment, Run, append_main_report, read_json, write_experiment
from common.platforms import cluster, data_dir, platform

from .prepare_runs import apply_params, build_runs, parameter_args
from .probe import probe


class Timeline:
    def __init__(self, path):
        self.path = path

    def __call__(self, event, note=""):
        line = f"{event} {time.strftime('%Y-%m-%dT%H:%M:%S')} {time.time():.3f} {note}".rstrip()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(f"[quick] {line}", flush=True)


def wait_ready(name, port, timeout, log_path, health_path="/health"):
    """Wait until the server answers 200 on its engine's health_path (common.engines)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{health_path}", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        if not docker.running(name):
            raise RuntimeError(f"the server exited during start-up; see {log_path}")
        time.sleep(5)
    raise TimeoutError(f"the server was not ready after {timeout} s; see {log_path}")


def post(port, path, body=None):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST",
                                 headers={"Content-Type": "application/json"} if body is not None else {})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.status


def run_quick(exp_path, run: Run, port, profiles_root, ready_timeout=2400, mounts=()):
    """Serve, benchmark (and profile) one run; fills run.bench_results / profiles_dir. Returns run.results()."""
    out = os.path.join(exp_path, "runs", run.run_id)
    os.makedirs(out, exist_ok=True)
    run.bench_results = out
    run.profiles_dir = os.path.join(profiles_root, run.run_id)
    timeline = Timeline(os.path.join(out, "timeline.txt"))
    # A name of its own per run (the previous run's container may still be in removal), labelled with its owner and
    # port: a leftover of an interrupted run on this port is found by them and removed first
    labels = {"gentic.quick.owner": os.getuid(), "gentic.quick.port": port}
    docker.remove_labeled(labels, timeout=5)
    docker.stop(f"gentic-quick-{os.getuid()}-{port}", timeout=5)  # a leftover from before names were per run
    name = f"gentic-quick-{os.getuid()}-{port}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    plat = platform()
    vllm = run.engine == "vllm"
    serve = engines.ENGINES[run.engine].serve_args(run.model, port) + run.vllm_args
    env = dict(e.split("=", 1) for e in run.envs)
    trace_mounts = []
    if run.profile:
        trace_dir = os.path.join(run.profiles_dir, "replica-0")
        os.makedirs(trace_dir, exist_ok=True)
        prefix, trace_env, trace_mounts, trace_flags = docker.traced_server(run.vllm_image, trace_dir, run.engine, plat)
        serve = [*prefix, *serve, *trace_flags]
        env.update(trace_env)
    overlay = docker.overlay_from_dir(run.patch, run.engine) if run.patch else None
    if run.patch and not overlay:
        raise SystemExit(f"--patch {run.patch}: no engine files in it (pass the folder `kernels patch` printed)")
    client_image = None if vllm else images.resolve(engine="vllm")
    if client_image and not images.exists(client_image):  # pull before the server starts, not in the benchmark
        subprocess.run(["docker", "pull", client_image], check=True, capture_output=True)
    cmd = docker.run_args(run.vllm_image, gpus=run.gpus, volumes=trace_mounts,
                          mounts=[exp_path, *mounts] + ([run.profiles_dir] if run.profile else []),
                          env=env, name=name, labels=labels, detach=True, overlay=overlay,
                          entrypoint=serve[0]) + serve[1:]
    with open(os.path.join(out, "docker_cmd.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n")
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    log_path = os.path.join(out, "server.log")
    with open(log_path, "w") as log_file:  # the child has its own copy of the file
        logger = subprocess.Popen(["docker", "logs", "-f", name], stdout=log_file, stderr=subprocess.STDOUT)
    try:
        timeline("SERVER_START", run.vllm_image)
        wait_ready(name, port, ready_timeout, log_path, engines.ENGINES[run.engine].health_path)
        timeline("SERVER_READY")
        if run.profile:
            post(port, "/start_profile", engines.ENGINES[run.engine].profile_start)
            timeline("START_PROFILE")
        b = run.bench
        # vLLM's client in the server's container, or in a container of the vLLM image (another engine)
        client = ["docker", "exec", name, "vllm"] if vllm else docker.run_args(
            client_image, gpus="none", mounts=[exp_path], entrypoint="vllm")
        client += ["bench", "serve", "--model", run.model,
                  "--base-url", f"http://127.0.0.1:{port}", "--dataset-name", "random",
                  "--random-input-len", str(b["input_len"]), "--random-output-len", str(b["output_len"]),
                  "--num-prompts", str(b["num_prompts"]), "--max-concurrency", str(b["concurrency"]),
                  "--ignore-eos", "--seed", "0", "--save-result", "--result-dir", out, "--result-filename",
                  "bench.json", "--percentile-metrics", "ttft,tpot,itl,e2el"]
        mode = run.flag("tokenizer-mode")  # the client loads the tokenizer as the server does
        if mode not in (None, True):
            client += ["--tokenizer-mode", str(mode)]
        if run.flag("trust-remote-code"):
            client.append("--trust-remote-code")
        timeline("BENCH_START")
        with open(os.path.join(out, "bench.log"), "w") as f:
            rc = subprocess.run(client, stdout=f, stderr=subprocess.STDOUT).returncode
        timeline("BENCH_END", f"exit {rc}")
        if run.profile:
            post(port, "/stop_profile")
            timeline("STOP_PROFILE")
        if rc:
            raise RuntimeError(f"vllm bench serve exited {rc}; see {out}/bench.log")
        probe(run.model, port, os.path.join(out, "probe.json"))
        timeline("PROBE_DONE")
    finally:
        docker.stop(name)  # SIGTERM: nsys writes the report when vLLM exits
        logger.wait(timeout=60)
        timeline("SERVER_STOPPED")
    if run.profile and plat.trace_tool == "nsys":  # a rocprofv3 trace is converted by the profiling library
        export_sqlite(os.path.join(run.profiles_dir, "replica-0", "trace.nsys-rep"))
    return run.results()


def export_sqlite(rep):
    """trace.sqlite next to the trace (the profiling library's input), with the host's nsys."""
    if not os.path.isfile(rep):
        print(f"[quick] WARNING: no trace at {rep}", flush=True)
        return None
    nsys = cluster().tool_exe("nsys")
    out = rep[: -len(".nsys-rep")] + ".sqlite"
    subprocess.run([nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", out, rep], check=True,
                   capture_output=True)
    return out


def overlay_dir(patch):
    """The overlay folder of --patch: the folder itself, or the one its patch.json names (kernels/patch/)."""
    if not patch:
        return None
    return read_json(os.path.join(patch, "patch.json"), {}).get("overlay") or os.path.abspath(patch)


def build_parser():
    p = argparse.ArgumentParser(prog="benchmarking quick", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    layout.add_arguments(p)
    images.add_arguments(p)
    r = p.add_argument_group("this run")
    r.add_argument("--add", action="store_true",
                   help="add the run to the experiment the flags select (default: a new experiment_N)")
    r.add_argument("--run-id", default=None,
                   help="name of the run (default: base; patched with --patch; hp-<flag>-<value> with --run-set); "
                        "an existing run of that name is replaced")
    r.add_argument("--run-set", action="append", default=[], metavar="FLAG=VALUE",
                   help="a `vllm serve` flag for this run only (a hyper-parameter trial; not in the signature)")
    r.add_argument("--run-env", action="append", default=[], metavar="NAME=VALUE",
                   help="an environment variable of the server for this run only (e.g. NCCL_PROTO=LL128)")
    r.add_argument("--hyper-param-search", "--search", dest="hyper_param_search", action="store_true",
                   help="one run per combination of the preset's var_params (run ids 0001__seq-32, ...); without it, "
                        "one run with the first value of each")
    r.add_argument("--profile", action="store_true", help="trace the benchmark window (the platform's trace tool: nsys on NVIDIA, rocprofv3 on AMD)")
    r.add_argument("--patch", nargs="?", const="auto",
                   help="serve with a kernel patch: alone, the selected experiment's (kernels/patch), and the run is "
                        "added to it; or a folder of vllm/... files to mount over the installed vLLM")
    r.add_argument("--gpus", default=None, help="GPU(s) of the server, e.g. 4 or 4,5 (default: the cluster's bench GPU)")
    r.add_argument("--port", type=int, help="server port (default 18000 + first GPU)")
    r.add_argument("--capture", help=argparse.SUPPRESS)      # kernels capture: what to record (kernels/capture.py)
    r.add_argument("--capture-dir", help=argparse.SUPPRESS)  # and where
    return p


def main(argv=None):
    bench(argv)
    return 0


def bench(argv=None):
    """Run one quick benchmark from command-line arguments; returns (experiment path, the run's results)."""
    args = build_parser().parse_args(argv)
    adding = args.add or args.patch == "auto" or args.experiment_path or args.experiment_number is not None
    if adding:
        path = layout.resolve(args)
        exp = Experiment.open(path)
        if exp.meta.get("kind") == "mlperf" and args.capture:  # kernels capture: serve the MLPerf run's own config
            cfg = mlperf_capture_config(exp)
        elif exp.meta.get("kind") != "quick":
            raise SystemExit(f"{path} is not a quick experiment: quick runs go in their own")
        else:
            q = exp.meta["quick"]
            cfg = layout.quick_config(q["preset"], q.get("set", []), q.get("env", []), q.get("engine"),
                                      **q.get("load", {}))
        runs, meta = list(exp.runs), dict(exp.meta)
        lay = layout.Layout.from_path(path)
        profiles_root = lay.profiles if lay else os.path.join(exp.data_path, "profiles")
    else:
        kind, sig, plat, cfg = layout.selection(args) or layout.selection(argparse.Namespace(
            preset=layout.default_preset(), set=[], env=[]))
        if kind != "quick":
            raise SystemExit("benchmarking quick takes quick flags (--preset, --set, ...); MLPerf: benchmarking mlperf")
        lay = layout.claim("quick", sig, plat)
        path, runs, profiles_root = lay.engines, [], lay.profiles
        meta = {"kind": "quick", "signature": sig, "platform": plat, "data_path": lay.big,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "quick": {"preset": cfg["preset"], "set": args.set, "env": args.env,
                          "load": {k: getattr(args, k) for k in layout.QUICK_LOAD if getattr(args, k) is not None}}}
        if cfg["engine"] != "vllm":
            meta["quick"]["engine"] = cfg["engine"]
    if args.patch == "auto":
        args.patch = os.path.join(path, "kernels", "patch")
    gpus = str(args.gpus or cfg.get("gpus") or cluster().gpus.get("bench", "0"))  # here: --help needs no cluster
    # the command line, else the preset's image or pin, else the environment (common.images.resolve)
    image = images.resolve(args.image, args.image_src, args.pin, engine=cfg.get("engine", "vllm"),
                           pinned=cfg.get("vllm_pin"), pinned_image=cfg.get("image"))
    if args.hyper_param_search:  # the preset's var_params grid, as in the MLPerf search configs
        trials = [(args.run_id + rid if args.run_id else rid, params)
                  for rid, params in build_runs({"vllm_config": cfg["vllm_config"]}, "search")]
    else:  # the first value of each var_param, then --run-set
        sets = [{"name": layout.flag_name(k), "value": layout.parse_value(v)}
                for k, _, v in (kv.partition("=") for kv in args.run_set)]
        _, first = next(build_runs({"vllm_config": cfg["vllm_config"]}, "search", search=False))
        params = [p for p in first if p["name"] not in {s["name"] for s in sets}] + sets
        rid = args.run_id or ("patched" if args.patch else
                              "hp-" + "-".join(kv.replace("=", "-") for kv in args.run_set) if args.run_set else "base")
        if not args.run_id and any(r.run_id == rid for r in runs):
            raise SystemExit(f"{path} already has a run {rid}: name this one with --run-id")
        trials = [(rid, params)]
    meta.pop("version", None)
    results = None
    for run_id, params in trials:
        vargs, envs, used = run_flags(cfg, params, gpus)
        names = {e.partition("=")[0] for e in args.run_env}
        envs = [e for e in envs if e.partition("=")[0] not in names] + list(args.run_env)
        mounts = []
        if args.capture:  # record launches in every server process (kernels capture)
            from common.paths import SRC_DIR
            from kernels.capture import ENV_DIR, ENV_TARGETS, SITE_DIR
            os.makedirs(args.capture_dir, exist_ok=True)
            envs += [f"{ENV_TARGETS}={args.capture}", f"{ENV_DIR}={args.capture_dir}",
                     f"PYTHONPATH={SITE_DIR}:{SRC_DIR}"]
            mounts += [SRC_DIR, args.capture_dir]
        run = Run(run_id=run_id, model=cfg["model"], vllm_args=vargs, envs=envs, profile=args.profile,
                  vllm_image=image, data_folder=data_dir(), patch=overlay_dir(args.patch), gpus=used,
                  bench=dict(cfg["bench"], params=params), engine=cfg.get("engine", "vllm"))
        runs = [r for r in runs if r.run_id != run_id]
        print(f"[quick] experiment {path}, run {run.run_id}", flush=True)
        port = args.port or 18000 + int(used.split(",")[0])
        try:
            results = run_quick(path, run, port, profiles_root, mounts=mounts)
        finally:
            runs.append(run)
            write_experiment(path, runs, **meta)
        print(json.dumps(results, indent=2))
    print(f"[quick] experiment {path}")
    by_id = {r.run_id: r for r in runs}
    done = [(rid, by_id[rid].results()) for rid, _ in trials]
    append_main_report(path, "benchmarking quick", [
        f"run {rid}: " + (f"{res.get('output_throughput', 0):,.1f} output tok/s, median TPOT "
                          f"{res.get('median_tpot_ms', 0):.2f} ms" if res else "no results") for rid, res in done],
        links=[os.path.join(path, "runs", rid, "bench.json") for rid, _ in done])
    return path, results


# The load of a capture run on an MLPerf experiment: enough requests to reach every batch size up to 64, briefly
CAPTURE_LOAD = {"input_len": 1024, "output_len": 128, "num_prompts": 128, "concurrency": 64}


def mlperf_capture_config(exp):
    """A quick configuration that serves an MLPerf experiment's profiled run as it was served (its resolved server
    config: flags, environment, image) on all the GPUs it used, under a short random-token load."""
    import yaml
    run = exp.run()
    with open(os.path.join(run.bench_results, "server_config_resolved.yaml"), encoding="utf-8") as f:
        server = yaml.safe_load(f)
    vcfg = {"env": dict(server["vllm_config"].get("env") or {}),
            "fixed_params": dict(server["vllm_config"]["fixed_params"])}
    n = engines.ENGINES[run.engine].gpus(vcfg["fixed_params"])  # the resolved flags are the run's engine's
    return dict(preset=None, model=run.model, vllm_pin=server["launch"].get("vllm_pin"), image=run.vllm_image,
                vllm_config=vcfg, bench=dict(CAPTURE_LOAD), overrides={}, gpus=",".join(map(str, range(n))),
                engine=run.engine, flag_engine=run.engine)


def run_flags(cfg, params, gpus):
    """(server args, env, the GPUs used) of one run: the experiment's vllm_config with the run's params applied
    by the same code as the MLPerf harness (TP x DP must divide the GPUs; capture sizes capped). One server: with
    more GPUs than TP x DP, the first TP x DP are used. The flags are the preset's engine's (flag_engine); on another
    engine they are translated (common.engines)."""
    import copy
    run_engine = engines.ENGINES[cfg.get("engine", "vllm")]
    flag_engine = engines.ENGINES[cfg.get("flag_engine", "vllm")]
    if flag_engine is not run_engine and flag_engine.name != "vllm":
        raise ValueError(f"a {flag_engine.name} preset runs on {flag_engine.name} only (its flags are not vLLM's)")
    vcfg = copy.deepcopy(cfg["vllm_config"])
    gpu_list = gpus.split(",")
    if len(gpu_list) > 1:
        vcfg["fixed_params"].setdefault(flag_engine.tp_flag, len(gpu_list))
    _, per_server = apply_params(vcfg, params, max_gpus=len(gpu_list), engine=flag_engine)
    envs = [f"{k}={v}" for k, v in (vcfg.get("env") or {}).items()]
    return parameter_args(run_engine.translate(vcfg["fixed_params"]) if flag_engine is not run_engine
                          else vcfg["fixed_params"]), envs, ",".join(gpu_list[:per_server])

if __name__ == "__main__":
    sys.exit(main())
